use anyhow::{anyhow, Result};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use crate::media::PreprocessedImage;
use crate::model::box_head::BoxPrediction;
use crate::model::span_head::SpanAnswer;
use crate::model::{HerbEngine, SpanRequest};
use crate::render::{MediaContext, SequencePass};

/// Concurrent-load coalescing window: only armed when true concurrency is observed
/// (`>= 2` requests queued simultaneously or backlog overflow). Under `C = 1` traffic
/// (even tight back-to-back loops), batches fire immediately with `0us` sleep.
const CONCURRENT_COALESCE_WINDOW: Duration = Duration::from_millis(20);

#[derive(Debug, Clone, Copy)]
pub struct BatcherConfig {
    pub max_batch_size: usize,
    pub max_batch_tokens: usize,
    pub batch_wait_us: u64,
    pub queue_capacity: usize,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 32,
            max_batch_tokens: 32768,
            batch_wait_us: 500,
            queue_capacity: 1024,
        }
    }
}

struct BatchItem {
    pass: SequencePass,
    calibrate: bool,
    /// Reply carries `(logits, batch_id, pure_gpu_batch_ms)` so `Server-Timing` can
    /// deduplicate shared micro-batches and sum split micro-batches accurately.
    reply: oneshot::Sender<Result<(Vec<f32>, u64, f64)>>,
}

struct MediaEncodeJob {
    images: Vec<PreprocessedImage>,
    audios: Vec<(Vec<f32>, usize, usize)>,
    cache_key: Option<[u8; 32]>,
    reply: oneshot::Sender<Result<Option<Arc<MediaContext>>>>,
}

struct BoxJob {
    state: Value,
    question: Value,
    image: PreprocessedImage,
    parse_json_state: bool,
    reply: oneshot::Sender<Result<BoxPrediction>>,
}

struct BoxMediaJob {
    state: Value,
    question: Value,
    media: Arc<MediaContext>,
    parse_json_state: bool,
    reply: oneshot::Sender<Result<(BoxPrediction, f64)>>,
}

struct BoxMediaBatchJob {
    state: Value,
    questions: Vec<Value>,
    medias: Vec<Arc<MediaContext>>,
    media_keys: Option<Vec<Vec<String>>>,
    parse_json_state: bool,
    reply: oneshot::Sender<Result<(Vec<BoxPrediction>, f64)>>,
}

struct SpanJob {
    req: SpanRequest,
    reply: oneshot::Sender<Result<(SpanAnswer, usize, f64)>>,
}

#[cfg_attr(not(feature = "flash-attn"), allow(dead_code))]
struct PrefixScoreJob {
    prefix_ids: Vec<u32>,
    adapter: Option<String>,
    suffix_passes: Vec<SequencePass>,
    calibrate: bool,
    reply: oneshot::Sender<Result<(Vec<Vec<f32>>, f64)>>,
}

enum WorkerMsg {
    ScoreMany(Vec<BatchItem>),
    ScoreWithPrefix(PrefixScoreJob),
    EncodeMedia(MediaEncodeJob),
    Box(BoxJob),
    BoxWithMedia(BoxMediaJob),
    BoxBatchWithMedia(BoxMediaBatchJob),
    Span(SpanJob),
}

#[derive(Clone)]
pub struct DynamicBatcher {
    tx: mpsc::Sender<WorkerMsg>,
    drop_tx: std::sync::mpsc::Sender<Vec<Arc<MediaContext>>>,
}

impl DynamicBatcher {
    pub fn spawn(engine: Arc<HerbEngine>, cfg: BatcherConfig) -> Self {
        let cap = cfg.queue_capacity.max(64);
        let (tx, rx) = mpsc::channel::<WorkerMsg>(cap);
        let (drop_tx, drop_rx) = std::sync::mpsc::channel::<Vec<Arc<MediaContext>>>();
        let is_varlen = !engine.is_pure_eg2()
            && cfg!(feature = "flash-attn")
            && engine.device.is_cuda()
            && matches!(
                engine.dtype,
                candle_core::DType::BF16 | candle_core::DType::F16
            );

        std::thread::Builder::new()
            .name("herb-batch-worker".to_string())
            .spawn(move || worker_loop(engine, rx, drop_rx, cfg, is_varlen))
            .expect("failed to spawn herb-batch-worker thread");

        Self { tx, drop_tx }
    }

    /// Hand `Arc<MediaContext>` ownership back to the single CUDA batcher worker thread so
    /// CUDA tensor drops (`CudaSlice::drop`) never execute on un-bound Tokio HTTP threads.
    pub fn retire_media(&self, contexts: Vec<Arc<MediaContext>>) {
        if !contexts.is_empty() {
            let _ = self.drop_tx.send(contexts);
        }
    }

    pub async fn encode_media(
        &self,
        images: Vec<PreprocessedImage>,
        audios: Vec<(Vec<f32>, usize, usize)>,
    ) -> Result<Option<Arc<MediaContext>>> {
        self.encode_media_cached(images, audios, None).await
    }

    /// Encode preprocessed media on the GPU worker thread and optionally insert into
    /// `engine.media_cache` on the same GPU thread so LRU evictions never drop CUDA
    /// tensors on a Tokio HTTP worker thread.
    pub async fn encode_media_cached(
        &self,
        images: Vec<PreprocessedImage>,
        audios: Vec<(Vec<f32>, usize, usize)>,
        cache_key: Option<[u8; 32]>,
    ) -> Result<Option<Arc<MediaContext>>> {
        if images.is_empty() && audios.is_empty() {
            return Ok(None);
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::EncodeMedia(MediaEncodeJob {
                images,
                audios,
                cache_key,
                reply: reply_tx,
            }))
            .await
            .map_err(|_| anyhow!("inference batcher worker has shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("inference batcher dropped response channel"))?
    }

    pub async fn submit_box(
        &self,
        state: Value,
        question: Value,
        image: PreprocessedImage,
        parse_json_state: bool,
    ) -> Result<BoxPrediction> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::Box(BoxJob {
                state,
                question,
                image,
                parse_json_state,
                reply: reply_tx,
            }))
            .await
            .map_err(|_| anyhow!("inference batcher worker has shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("inference batcher dropped response channel"))?
    }

    pub async fn submit_box_with_media(
        &self,
        state: Value,
        question: Value,
        media: Arc<MediaContext>,
        parse_json_state: bool,
    ) -> Result<(BoxPrediction, f64)> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::BoxWithMedia(BoxMediaJob {
                state,
                question,
                media,
                parse_json_state,
                reply: reply_tx,
            }))
            .await
            .map_err(|_| anyhow!("inference batcher worker has shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("inference batcher dropped response channel"))?
    }

    pub async fn submit_box_batch_with_media(
        &self,
        state: Value,
        questions: Vec<Value>,
        medias: Vec<Arc<MediaContext>>,
        media_keys: Option<Vec<Vec<String>>>,
        parse_json_state: bool,
    ) -> Result<(Vec<BoxPrediction>, f64)> {
        if questions.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::BoxBatchWithMedia(BoxMediaBatchJob {
                state,
                questions,
                medias,
                media_keys,
                parse_json_state,
                reply: reply_tx,
            }))
            .await
            .map_err(|_| anyhow!("inference batcher worker has shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("inference batcher dropped response channel"))?
    }

    pub async fn submit_span(&self, req: SpanRequest) -> Result<(SpanAnswer, usize, f64)> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::Span(SpanJob {
                req,
                reply: reply_tx,
            }))
            .await
            .map_err(|_| anyhow!("inference batcher worker has shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("inference batcher dropped response channel"))?
    }

    /// Submit all passes for a request atomically as a single channel message so a
    /// multi-question request is never split across GPU batches by wakeup races.
    pub async fn submit_many(
        &self,
        passes: Vec<SequencePass>,
        calibrate: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let (logits, _gpu_ms) = self.submit_many_timed(passes, calibrate).await?;
        Ok(logits)
    }

    /// Like `submit_many`, also returning the pure GPU `score_batch` duration (ms) measured
    /// inside the batcher worker thread (excluding channel + coalescing queue time).
    pub async fn submit_many_timed(
        &self,
        passes: Vec<SequencePass>,
        calibrate: bool,
    ) -> Result<(Vec<Vec<f32>>, f64)> {
        let (results, gpu_ms, _batch_ids) = self.submit_many_traced(passes, calibrate).await?;
        Ok((results, gpu_ms))
    }

    /// Like `submit_many_timed`, also returning the deduplicated worker `batch_id`s
    /// invoked to score `passes` (`len() == 1` when all passes ran in one packed batch).
    pub async fn submit_many_traced(
        &self,
        passes: Vec<SequencePass>,
        calibrate: bool,
    ) -> Result<(Vec<Vec<f32>>, f64, Vec<u64>)> {
        if passes.is_empty() {
            return Ok((Vec::new(), 0.0, Vec::new()));
        }
        let mut items = Vec::with_capacity(passes.len());
        let mut receivers = Vec::with_capacity(passes.len());
        for pass in passes {
            let (reply_tx, reply_rx) = oneshot::channel();
            items.push(BatchItem {
                pass,
                calibrate,
                reply: reply_tx,
            });
            receivers.push(reply_rx);
        }

        self.tx
            .send(WorkerMsg::ScoreMany(items))
            .await
            .map_err(|_| anyhow!("inference batcher worker has shut down"))?;

        let mut results = Vec::with_capacity(receivers.len());
        let mut timing_samples: Vec<(u64, f64)> = Vec::with_capacity(receivers.len());
        for rx in receivers {
            let (logits, batch_id, batch_gpu_ms) = rx
                .await
                .map_err(|_| anyhow!("inference batcher dropped response channel"))??;
            timing_samples.push((batch_id, batch_gpu_ms));
            results.push(logits);
        }
        let gpu_ms = aggregate_batch_gpu_ms(&timing_samples);
        let batch_ids = collect_unique_batch_ids(&timing_samples);
        Ok((results, gpu_ms, batch_ids))
    }

    /// Encode (or hit LRU cache) `StatePrefixKv` once and score `suffix_passes` on the
    /// GPU worker thread so cached prefix KV CUDA tensors are always created and evicted
    /// on the single GPU worker thread.
    pub async fn submit_with_prefix_timed(
        &self,
        prefix_ids: Vec<u32>,
        adapter: Option<String>,
        suffix_passes: Vec<SequencePass>,
        calibrate: bool,
    ) -> Result<(Vec<Vec<f32>>, f64)> {
        if suffix_passes.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::ScoreWithPrefix(PrefixScoreJob {
                prefix_ids,
                adapter,
                suffix_passes,
                calibrate,
                reply: reply_tx,
            }))
            .await
            .map_err(|_| anyhow!("inference batcher worker has shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("inference batcher dropped response channel"))?
    }
}

fn aggregate_batch_gpu_ms(samples: &[(u64, f64)]) -> f64 {
    let mut seen: HashMap<u64, f64> = HashMap::new();
    for &(batch_id, ms) in samples {
        seen.entry(batch_id).or_insert(ms);
    }
    seen.values().sum()
}

fn collect_unique_batch_ids(samples: &[(u64, f64)]) -> Vec<u64> {
    let mut ids = Vec::new();
    for &(batch_id, _) in samples {
        if !ids.contains(&batch_id) {
            ids.push(batch_id);
        }
    }
    ids
}

fn fits_token_budget(
    cur_count: usize,
    cur_max_len: usize,
    cur_sum_len: usize,
    cand_len: usize,
    max_batch_tokens: usize,
    is_varlen: bool,
) -> bool {
    if cur_count == 0 {
        return true;
    }
    if is_varlen {
        cur_sum_len + cand_len <= max_batch_tokens
    } else {
        let next_max = cur_max_len.max(cand_len);
        next_max * (cur_count + 1) <= max_batch_tokens
    }
}

fn drain_backlog_into_batch(
    backlog: &mut VecDeque<BatchItem>,
    batch: &mut Vec<BatchItem>,
    cur_max_len: &mut usize,
    cur_sum_len: &mut usize,
    max_b: usize,
    max_toks: usize,
    is_varlen: bool,
) {
    while batch.len() < max_b {
        let Some(front) = backlog.front() else {
            break;
        };
        let cand_len = front.pass.total_len();
        if fits_token_budget(
            batch.len(),
            *cur_max_len,
            *cur_sum_len,
            cand_len,
            max_toks,
            is_varlen,
        ) {
            let item = backlog.pop_front().unwrap();
            *cur_max_len = (*cur_max_len).max(cand_len);
            *cur_sum_len += cand_len;
            batch.push(item);
        } else {
            break;
        }
    }
}

/// Anti-starvation cap: maximum consecutive infer rounds that may preempt waiting `EncodeMedia`
/// before forcing 1 media encode step forward.
const MAX_MEDIA_PREEMPT_ROUNDS: usize = 4;
/// Anti-starvation wall-clock bound for a waiting `EncodeMedia` head job.
const MAX_MEDIA_PREEMPT_WAIT: Duration = Duration::from_millis(600);

struct WorkerBacklogs {
    text_score: VecDeque<BatchItem>,
    mm_score: VecDeque<BatchItem>,
    prefix_score: VecDeque<PrefixScoreJob>,
    box_single: VecDeque<BoxJob>,
    box_media: VecDeque<BoxMediaJob>,
    box_batch: VecDeque<BoxMediaBatchJob>,
    span: VecDeque<SpanJob>,
    media_encode: VecDeque<MediaEncodeJob>,
}

impl WorkerBacklogs {
    fn new() -> Self {
        Self {
            text_score: VecDeque::new(),
            mm_score: VecDeque::new(),
            prefix_score: VecDeque::new(),
            box_single: VecDeque::new(),
            box_media: VecDeque::new(),
            box_batch: VecDeque::new(),
            span: VecDeque::new(),
            media_encode: VecDeque::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.text_score.is_empty()
            && self.mm_score.is_empty()
            && self.prefix_score.is_empty()
            && self.box_single.is_empty()
            && self.box_media.is_empty()
            && self.box_batch.is_empty()
            && self.span.is_empty()
            && self.media_encode.is_empty()
    }

    fn has_ready_infer(&self) -> bool {
        !self.text_score.is_empty()
            || !self.mm_score.is_empty()
            || !self.box_batch.is_empty()
            || !self.box_media.is_empty()
            || !self.box_single.is_empty()
            || !self.span.is_empty()
            || !self.prefix_score.is_empty()
    }

    fn push(&mut self, msg: WorkerMsg) {
        match msg {
            WorkerMsg::ScoreMany(items) => {
                for item in items {
                    if !item.pass.use_vision() && !item.pass.use_audio() {
                        self.text_score.push_back(item);
                    } else {
                        self.mm_score.push_back(item);
                    }
                }
            }
            WorkerMsg::EncodeMedia(job) => self.media_encode.push_back(job),
            WorkerMsg::Box(job) => self.box_single.push_back(job),
            WorkerMsg::BoxWithMedia(job) => self.box_media.push_back(job),
            WorkerMsg::BoxBatchWithMedia(job) => self.box_batch.push_back(job),
            WorkerMsg::Span(job) => self.span.push_back(job),
            WorkerMsg::ScoreWithPrefix(job) => self.prefix_score.push_back(job),
        }
    }

    fn drain_channel(&mut self, rx: &mut mpsc::Receiver<WorkerMsg>) -> bool {
        let mut got_any = false;
        while let Ok(msg) = rx.try_recv() {
            got_any = true;
            self.push(msg);
        }
        got_any
    }
}

fn should_force_media_encode(
    media_waiting: bool,
    preempt_elapsed: Option<Duration>,
    media_preempted_rounds: usize,
) -> bool {
    media_waiting
        && (media_preempted_rounds >= MAX_MEDIA_PREEMPT_ROUNDS
            || preempt_elapsed
                .map(|d| d >= MAX_MEDIA_PREEMPT_WAIT)
                .unwrap_or(false))
}

#[allow(clippy::too_many_arguments)]
fn run_score_queue(
    engine: &HerbEngine,
    backlogs: &mut WorkerBacklogs,
    prioritize_text: bool,
    rx: &mut mpsc::Receiver<WorkerMsg>,
    coalescing_active: &mut bool,
    concurrent_until: &mut Option<Instant>,
    max_b: usize,
    max_toks: usize,
    wait_dur: Duration,
    is_varlen: bool,
    next_score_batch_id: &mut u64,
) {
    let mut batch = Vec::with_capacity(max_b);
    let mut cur_max_len = 0usize;
    let mut cur_sum_len = 0usize;

    {
        let q = if prioritize_text {
            &mut backlogs.text_score
        } else {
            &mut backlogs.mm_score
        };
        drain_backlog_into_batch(
            q,
            &mut batch,
            &mut cur_max_len,
            &mut cur_sum_len,
            max_b,
            max_toks,
            is_varlen,
        );
    }

    // Drain any immediately queued channel items without sleeping
    loop {
        let q_empty = if prioritize_text {
            backlogs.text_score.is_empty()
        } else {
            backlogs.mm_score.is_empty()
        };
        if !q_empty || batch.len() >= max_b {
            break;
        }
        if backlogs.drain_channel(rx) {
            *coalescing_active = true;
            *concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
            let q = if prioritize_text {
                &mut backlogs.text_score
            } else {
                &mut backlogs.mm_score
            };
            drain_backlog_into_batch(
                q,
                &mut batch,
                &mut cur_max_len,
                &mut cur_sum_len,
                max_b,
                max_toks,
                is_varlen,
            );
        } else {
            break;
        }
    }

    // Coalescing window ONLY when real C>=2 concurrency is active (0us sleep on C=1)
    let q_empty = if prioritize_text {
        backlogs.text_score.is_empty()
    } else {
        backlogs.mm_score.is_empty()
    };
    if *coalescing_active && q_empty && batch.len() < max_b && !wait_dur.is_zero() {
        let deadline = Instant::now() + wait_dur;
        while batch.len() < max_b && Instant::now() < deadline {
            let still_empty = if prioritize_text {
                backlogs.text_score.is_empty()
            } else {
                backlogs.mm_score.is_empty()
            };
            if !still_empty {
                break;
            }
            match rx.try_recv() {
                Ok(msg) => {
                    *concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                    backlogs.push(msg);
                    let q = if prioritize_text {
                        &mut backlogs.text_score
                    } else {
                        &mut backlogs.mm_score
                    };
                    drain_backlog_into_batch(
                        q,
                        &mut batch,
                        &mut cur_max_len,
                        &mut cur_sum_len,
                        max_b,
                        max_toks,
                        is_varlen,
                    );
                }
                Err(mpsc::error::TryRecvError::Empty) => {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    std::thread::sleep(rem.min(Duration::from_micros(50)));
                }
                Err(mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
    }

    // Group by (use_vision, use_audio, calibrate) so pure text runs first cleanly
    let mut groups_map: HashMap<(bool, bool, bool), Vec<BatchItem>> = HashMap::new();
    for item in batch {
        groups_map
            .entry((
                item.pass.use_vision(),
                item.pass.use_audio(),
                item.calibrate,
            ))
            .or_default()
            .push(item);
    }
    let mut groups: Vec<((bool, bool, bool), Vec<BatchItem>)> = groups_map.into_iter().collect();
    groups.sort_by_key(|(k, _)| *k);

    for ((_vis, _aud, calibrate), mut group) in groups {
        if group.is_empty() {
            continue;
        }
        group.sort_by_key(|it| it.pass.total_len());
        let mut passes: Vec<SequencePass> = Vec::with_capacity(group.len());
        let mut replies = Vec::with_capacity(group.len());
        for item in group {
            passes.push(item.pass);
            replies.push(item.reply);
        }
        let batch_size = passes.len();
        let sum_seq_len: usize = passes.iter().map(|p| p.total_len()).sum();
        let max_seq_len = passes.iter().map(|p| p.total_len()).max().unwrap_or(0);
        let t_gpu = Instant::now();
        let batch_id = *next_score_batch_id;
        *next_score_batch_id = next_score_batch_id.wrapping_add(1).max(1);
        match engine.score_batch(&passes, calibrate) {
            Ok(all_logits) => {
                let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                tracing::debug!(
                    target: "herb_serve::pass_trace",
                    batch_id,
                    batch_size,
                    max_seq_len,
                    sum_seq_len,
                    is_varlen,
                    calibrate,
                    gpu_ms,
                    "score_batch_completed"
                );
                for (reply, logits) in replies.into_iter().zip(all_logits.into_iter()) {
                    let _ = reply.send(Ok((logits, batch_id, gpu_ms)));
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for reply in replies {
                    let _ = reply.send(Err(anyhow!("{msg}")));
                }
            }
        }
    }
}

fn run_media_encode_step(
    engine: &HerbEngine,
    backlogs: &mut WorkerBacklogs,
    rx: &mut mpsc::Receiver<WorkerMsg>,
    coalescing_active: bool,
    concurrent_until: &mut Option<Instant>,
    max_b: usize,
    wait_dur: Duration,
) {
    let Some(first_job) = backlogs.media_encode.pop_front() else {
        return;
    };
    // EG2 encodes 1 image/audio tensor at a time internally, so capping batch size at 1
    // avoids coalescing multiple heavy ViT/Conformer passes and lets waiting text jump in
    // between every single media encode (~150-320ms bound instead of seconds).
    if engine.is_eg2() {
        let refs = [(first_job.images.as_slice(), first_job.audios.as_slice())];
        match engine.encode_preprocessed_media_batch(&refs) {
            Ok(mut ctxs) => {
                let ctx = ctxs.pop().flatten();
                if let (Some(k), Some(ref c)) = (first_job.cache_key, &ctx) {
                    engine.media_cache.insert(k, c.clone());
                }
                let _ = first_job.reply.send(Ok(ctx));
            }
            Err(err) => {
                let _ = first_job.reply.send(Err(anyhow!("{err}")));
            }
        }
        return;
    }

    const MAX_MEDIA_ITEMS: usize = 16;
    let mut jobs = Vec::with_capacity(max_b.min(MAX_MEDIA_ITEMS));
    let mut cur_imgs = first_job.images.len();
    let mut cur_auds = first_job.audios.len();
    jobs.push(first_job);

    // Pull additional already-queued EncodeMedia jobs up to MAX_MEDIA_ITEMS when no text/infer awaits
    while jobs.len() < max_b && cur_imgs < MAX_MEDIA_ITEMS && cur_auds < MAX_MEDIA_ITEMS {
        let Some(next_job) = backlogs.media_encode.front() else {
            break;
        };
        if cur_imgs + next_job.images.len() <= MAX_MEDIA_ITEMS
            && cur_auds + next_job.audios.len() <= MAX_MEDIA_ITEMS
        {
            let job = backlogs.media_encode.pop_front().unwrap();
            cur_imgs += job.images.len();
            cur_auds += job.audios.len();
            jobs.push(job);
        } else {
            break;
        }
    }

    let media_wait = wait_dur.min(Duration::from_micros(250));
    if coalescing_active
        && !backlogs.has_ready_infer()
        && backlogs.media_encode.is_empty()
        && jobs.len() < max_b
        && cur_imgs < MAX_MEDIA_ITEMS
        && cur_auds < MAX_MEDIA_ITEMS
        && !media_wait.is_zero()
    {
        let deadline = Instant::now() + media_wait;
        while jobs.len() < max_b
            && cur_imgs < MAX_MEDIA_ITEMS
            && cur_auds < MAX_MEDIA_ITEMS
            && Instant::now() < deadline
        {
            match rx.try_recv() {
                Ok(WorkerMsg::EncodeMedia(job)) => {
                    *concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                    if cur_imgs + job.images.len() <= MAX_MEDIA_ITEMS
                        && cur_auds + job.audios.len() <= MAX_MEDIA_ITEMS
                    {
                        cur_imgs += job.images.len();
                        cur_auds += job.audios.len();
                        jobs.push(job);
                    } else {
                        backlogs.media_encode.push_back(job);
                        break;
                    }
                }
                Ok(other) => {
                    *concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                    backlogs.push(other);
                    break;
                }
                Err(mpsc::error::TryRecvError::Empty) => {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    std::thread::sleep(rem.min(Duration::from_micros(50)));
                }
                Err(mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
    }

    let refs: Vec<(&[PreprocessedImage], &[(Vec<f32>, usize, usize)])> = jobs
        .iter()
        .map(|j| (j.images.as_slice(), j.audios.as_slice()))
        .collect();
    match engine.encode_preprocessed_media_batch(&refs) {
        Ok(ctxs) => {
            for (job, ctx) in jobs.into_iter().zip(ctxs.into_iter()) {
                if let (Some(k), Some(ref c)) = (job.cache_key, &ctx) {
                    engine.media_cache.insert(k, c.clone());
                }
                let _ = job.reply.send(Ok(ctx));
            }
        }
        Err(err) => {
            let msg = err.to_string();
            for job in jobs {
                let _ = job.reply.send(Err(anyhow!("{msg}")));
            }
        }
    }
}

fn worker_loop(
    engine: Arc<HerbEngine>,
    mut rx: mpsc::Receiver<WorkerMsg>,
    drop_rx: std::sync::mpsc::Receiver<Vec<Arc<MediaContext>>>,
    cfg: BatcherConfig,
    is_varlen: bool,
) {
    #[cfg(feature = "cuda")]
    if let candle_core::Device::Cuda(ref cdev) = engine.device {
        let _ = cdev.cuda_stream().context().bind_to_thread();
    }
    let max_b = cfg.max_batch_size.max(1);
    let max_toks = cfg.max_batch_tokens.max(1);
    let wait_dur = Duration::from_micros(cfg.batch_wait_us);
    let mut backlogs = WorkerBacklogs::new();
    let mut concurrent_until: Option<Instant> = None;
    let mut next_score_batch_id: u64 = 1;
    let mut media_preempted_rounds: usize = 0;
    let mut preempt_started_at: Option<Instant> = None;
    let mut just_ran_media = false;

    loop {
        while let Ok(retired) = drop_rx.try_recv() {
            drop(retired);
        }
        let had_prequeued = !backlogs.is_empty();
        if !had_prequeued {
            match rx.blocking_recv() {
                Some(msg) => backlogs.push(msg),
                None => break,
            }
        }
        while let Ok(retired) = drop_rx.try_recv() {
            drop(retired);
        }
        if backlogs.drain_channel(&mut rx) || had_prequeued {
            concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
        }
        let mut coalescing_active = concurrent_until
            .map(|until| Instant::now() < until)
            .unwrap_or(false);

        let preempt_elapsed = preempt_started_at.map(|t| t.elapsed());
        let force_media = !just_ran_media
            && should_force_media_encode(
                !backlogs.media_encode.is_empty(),
                preempt_elapsed,
                media_preempted_rounds,
            );

        let mut note_infer_step = |backlogs: &WorkerBacklogs| {
            just_ran_media = false;
            if !backlogs.media_encode.is_empty() {
                media_preempted_rounds += 1;
                preempt_started_at.get_or_insert_with(Instant::now);
            } else {
                media_preempted_rounds = 0;
                preempt_started_at = None;
            }
        };

        if force_media {
            run_media_encode_step(
                &engine,
                &mut backlogs,
                &mut rx,
                coalescing_active,
                &mut concurrent_until,
                max_b,
                wait_dur,
            );
            media_preempted_rounds = 0;
            preempt_started_at = None;
            just_ran_media = true;
        } else if !backlogs.text_score.is_empty() {
            run_score_queue(
                &engine,
                &mut backlogs,
                true,
                &mut rx,
                &mut coalescing_active,
                &mut concurrent_until,
                max_b,
                max_toks,
                wait_dur,
                is_varlen,
                &mut next_score_batch_id,
            );
            note_infer_step(&backlogs);
        } else if let Some(job) = backlogs.prefix_score.pop_front() {
            let prefix_len = job.prefix_ids.len();
            let suffix_passes_len = job.suffix_passes.len();
            let calibrate = job.calibrate;
            let t_gpu = Instant::now();
            let res = {
                #[cfg(feature = "flash-attn")]
                {
                    engine
                        .encode_state_prefix_kv_for_adapter(&job.prefix_ids, job.adapter.as_deref())
                        .and_then(|kv| {
                            engine.score_batch_with_prefix_kv_for_adapter(
                                &kv,
                                &job.suffix_passes,
                                job.calibrate,
                                job.adapter.as_deref(),
                            )
                        })
                }
                #[cfg(not(feature = "flash-attn"))]
                {
                    let _ = &job;
                    Err(anyhow!(
                        "1x prefix KV requires `--features cuda,flash-attn`"
                    ))
                }
            };
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            if res.is_ok() {
                tracing::debug!(
                    target: "herb_serve::pass_trace",
                    prefix_len,
                    suffix_passes = suffix_passes_len,
                    calibrate,
                    gpu_ms,
                    "prefix_score_completed"
                );
            }
            let _ = job.reply.send(res.map(|logits| (logits, gpu_ms)));
            note_infer_step(&backlogs);
        } else if let Some(job) = backlogs.span.pop_front() {
            let t_gpu = Instant::now();
            let res = engine.predict_span(&job.req);
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            let _ = job
                .reply
                .send(res.map(|(ans, in_toks)| (ans, in_toks, gpu_ms)));
            note_infer_step(&backlogs);
        } else if !backlogs.mm_score.is_empty() {
            run_score_queue(
                &engine,
                &mut backlogs,
                false,
                &mut rx,
                &mut coalescing_active,
                &mut concurrent_until,
                max_b,
                max_toks,
                wait_dur,
                is_varlen,
                &mut next_score_batch_id,
            );
            note_infer_step(&backlogs);
        } else if let Some(job) = backlogs.box_batch.pop_front() {
            let t_gpu = Instant::now();
            let res = engine.predict_box_batch_with_media_keys(
                &job.state,
                &job.questions,
                &job.medias,
                job.media_keys.as_deref(),
                job.parse_json_state,
            );
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            let _ = job.reply.send(res.map(|ps| (ps, gpu_ms)));
            note_infer_step(&backlogs);
        } else if let Some(job) = backlogs.box_media.pop_front() {
            let t_gpu = Instant::now();
            let res = engine.predict_box_with_media(
                &job.state,
                &job.question,
                &job.media,
                job.parse_json_state,
            );
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            let _ = job.reply.send(res.map(|p| (p, gpu_ms)));
            note_infer_step(&backlogs);
        } else if let Some(job) = backlogs.box_single.pop_front() {
            let res = engine.predict_box_preprocessed(
                &job.state,
                &job.question,
                &job.image,
                job.parse_json_state,
            );
            let _ = job.reply.send(res);
            note_infer_step(&backlogs);
        } else if !backlogs.media_encode.is_empty() {
            run_media_encode_step(
                &engine,
                &mut backlogs,
                &mut rx,
                coalescing_active,
                &mut concurrent_until,
                max_b,
                wait_dur,
            );
            media_preempted_rounds = 0;
            preempt_started_at = None;
            just_ran_media = true;
        } else {
            just_ran_media = false;
        }

        if !rx.is_empty() || !backlogs.is_empty() {
            concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn test_aggregate_batch_gpu_ms_sums_split_microbatches() {
        // 4 items split across 2 micro-batches (batch_id 1 and 2): deduplicate within batch, sum across batches
        let split = &[(1, 590.0), (1, 590.0), (2, 610.0), (2, 610.0)];
        let total = aggregate_batch_gpu_ms(split);
        assert!((total - 1200.0).abs() < 1e-9);
        assert_eq!(collect_unique_batch_ids(split), vec![1, 2]);
        // Single micro-batch of 4 items: deduplicated to 1x
        let single_samples = &[(7, 42.5), (7, 42.5), (7, 42.5), (7, 42.5)];
        let single = aggregate_batch_gpu_ms(single_samples);
        assert!((single - 42.5).abs() < 1e-9);
        assert_eq!(collect_unique_batch_ids(single_samples), vec![7]);
    }

    #[test]
    fn test_should_force_media_encode_respects_anti_starvation_bounds() {
        assert!(!should_force_media_encode(false, Some(Duration::from_secs(5)), 99));
        assert!(!should_force_media_encode(true, Some(Duration::from_millis(10)), 0));
        assert!(!should_force_media_encode(
            true,
            Some(Duration::from_millis(100)),
            MAX_MEDIA_PREEMPT_ROUNDS - 1
        ));
        assert!(should_force_media_encode(
            true,
            Some(Duration::from_millis(10)),
            MAX_MEDIA_PREEMPT_ROUNDS
        ));
        assert!(should_force_media_encode(
            true,
            Some(MAX_MEDIA_PREEMPT_WAIT),
            0
        ));
    }

    #[tokio::test]
    async fn test_eg2_text_score_preempts_queued_media_encodes_hol_mitigation() {
        let dir = tempfile::tempdir().unwrap();
        crate::model::eg2_omni::write_synthetic_eg2_full_bundle(dir.path()).unwrap();
        let engine = Arc::new(
            HerbEngine::load(
                dir.path().to_str().unwrap(),
                Device::Cpu,
                DType::F32,
                Some(256),
                None,
                None,
                None,
                None,
                false,
            )
            .unwrap(),
        );
        let batcher = DynamicBatcher::spawn(
            engine.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 200,
                queue_capacity: 64,
            },
        );
        let eg2 = engine.eg2.as_ref().unwrap();
        let mut png24 = Vec::new();
        let img24 = image::RgbImage::from_fn(24, 24, |x, y| {
            image::Rgb([(x * 9 % 255) as u8, (y * 9 % 255) as u8, 80])
        });
        image::DynamicImage::ImageRgb8(img24)
            .write_to(&mut std::io::Cursor::new(&mut png24), image::ImageFormat::Png)
            .unwrap();
        let pre_img = engine.preprocess_raw_image(&png24, 256).unwrap();
        let state_v = serde_json::json!("State alpha beta");
        let (_meta, passes) = eg2
            .prepare_noul_passes(
                &state_v,
                Some(&Value::String("Healthy?".into())),
                None,
                None,
                256,
                crate::render::OverflowPolicy::Truncate,
                None,
            )
            .unwrap();

        let completion_order = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let mut futs = Vec::new();
        for idx in 0..4 {
            let b = batcher.clone();
            let img = pre_img.clone();
            let log = completion_order.clone();
            futs.push(tokio::spawn(async move {
                b.encode_media(vec![img], vec![]).await.unwrap();
                log.lock().unwrap().push(format!("media_{idx}"));
            }));
        }
        // Let worker start media_0 and queue media_1..media_3 ahead of text
        tokio::task::yield_now().await;
        let b_txt = batcher.clone();
        let log_txt = completion_order.clone();
        let txt_handle = tokio::spawn(async move {
            b_txt.submit_many_timed(passes, true).await.unwrap();
            log_txt.lock().unwrap().push("text".to_string());
        });

        txt_handle.await.unwrap();
        for h in futs {
            h.await.unwrap();
        }
        let order = completion_order.lock().unwrap().clone();
        let text_pos = order.iter().position(|s| s == "text").expect("text completed");
        assert!(
            text_pos < 4,
            "expected text to preempt queued EG2 media encodes (completion order: {order:?})"
        );
    }

    #[tokio::test]
    async fn test_worker_backlogs_drains_pure_text_before_mm_and_media() {
        let mut backlogs = WorkerBacklogs::new();
        let dummy_pass = |has_media: bool| SequencePass {
            input_ids: vec![2, 4, 1],
            q_span: (1, 2),
            o_spans: vec![(1, 2)],
            q_type_id: 2,
            unpadded_len: 3,
            truncated: false,
            dropped_state_tokens: 0,
            media: has_media.then(|| {
                Arc::new(MediaContext {
                    prefix: None,
                    prefix_len: 1,
                    vis_grids: None,
                    vis_proj_shapes: None,
                    vis_pooled: None,
                    box_static_feats: Arc::new(std::sync::OnceLock::new()),
                    aud_seq: None,
                    eg2_image_embeds: Vec::new(),
                    eg2_audio_embeds: Vec::new(),
                    use_vision: true,
                    use_audio: false,
                })
            }),
            raw_q_ids: None,
            raw_o_ids: None,
            adapter: None,
        };
        let (tx1, _rx1) = oneshot::channel();
        let (tx2, _rx2) = oneshot::channel();
        let (tx3, _rx3) = oneshot::channel();
        backlogs.push(WorkerMsg::ScoreMany(vec![
            BatchItem { pass: dummy_pass(true), calibrate: true, reply: tx1 },
            BatchItem { pass: dummy_pass(false), calibrate: true, reply: tx2 },
        ]));
        backlogs.push(WorkerMsg::EncodeMedia(MediaEncodeJob {
            images: Vec::new(),
            audios: Vec::new(),
            cache_key: None,
            reply: tx3,
        }));
        assert_eq!(backlogs.text_score.len(), 1);
        assert_eq!(backlogs.mm_score.len(), 1);
        assert_eq!(backlogs.media_encode.len(), 1);
    }
}
