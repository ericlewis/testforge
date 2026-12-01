use anyhow::{anyhow, Result};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use crate::media::PreprocessedImage;
use crate::model::box_head::BoxPrediction;
use crate::model::HerbEngine;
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
    reply: oneshot::Sender<Result<Vec<f32>>>,
}

struct MediaEncodeJob {
    images: Vec<PreprocessedImage>,
    audios: Vec<(Vec<f32>, usize, usize)>,
    reply: oneshot::Sender<Result<Option<Arc<MediaContext>>>>,
}

struct BoxJob {
    state: Value,
    question: Value,
    image: PreprocessedImage,
    parse_json_state: bool,
    reply: oneshot::Sender<Result<BoxPrediction>>,
}

enum WorkerMsg {
    ScoreMany(Vec<BatchItem>),
    EncodeMedia(MediaEncodeJob),
    Box(BoxJob),
}

#[derive(Clone)]
pub struct DynamicBatcher {
    tx: mpsc::Sender<WorkerMsg>,
}

impl DynamicBatcher {
    pub fn spawn(engine: Arc<HerbEngine>, cfg: BatcherConfig) -> Self {
        let cap = cfg.queue_capacity.max(64);
        let (tx, rx) = mpsc::channel::<WorkerMsg>(cap);
        let is_varlen = cfg!(feature = "flash-attn")
            && engine.device.is_cuda()
            && matches!(
                engine.dtype,
                candle_core::DType::BF16 | candle_core::DType::F16
            );

        std::thread::Builder::new()
            .name("herb-batch-worker".to_string())
            .spawn(move || worker_loop(engine, rx, cfg, is_varlen))
            .expect("failed to spawn herb-batch-worker thread");

        Self { tx }
    }

    pub async fn encode_media(
        &self,
        images: Vec<PreprocessedImage>,
        audios: Vec<(Vec<f32>, usize, usize)>,
    ) -> Result<Option<Arc<MediaContext>>> {
        if images.is_empty() && audios.is_empty() {
            return Ok(None);
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::EncodeMedia(MediaEncodeJob {
                images,
                audios,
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

    /// Submit all passes for a request atomically as a single channel message so a
    /// multi-question request is never split across GPU batches by wakeup races.
    pub async fn submit_many(
        &self,
        passes: Vec<SequencePass>,
        calibrate: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if passes.is_empty() {
            return Ok(Vec::new());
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
        for rx in receivers {
            let logits = rx
                .await
                .map_err(|_| anyhow!("inference batcher dropped response channel"))??;
            results.push(logits);
        }
        Ok(results)
    }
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

fn worker_loop(
    engine: Arc<HerbEngine>,
    mut rx: mpsc::Receiver<WorkerMsg>,
    cfg: BatcherConfig,
    is_varlen: bool,
) {
    let max_b = cfg.max_batch_size.max(1);
    let max_toks = cfg.max_batch_tokens.max(1);
    let wait_dur = Duration::from_micros(cfg.batch_wait_us);
    let mut pending: Option<WorkerMsg> = None;
    let mut score_backlog: VecDeque<BatchItem> = VecDeque::new();
    let mut concurrent_until: Option<Instant> = None;

    loop {
        let had_prequeued = !score_backlog.is_empty() || pending.is_some();
        let first_msg = if !score_backlog.is_empty() {
            WorkerMsg::ScoreMany(Vec::new())
        } else {
            match pending.take() {
                Some(msg) => msg,
                None => match rx.blocking_recv() {
                    Some(msg) => msg,
                    None => break,
                },
            }
        };

        if had_prequeued {
            concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
        }
        let mut coalescing_active = concurrent_until
            .map(|until| Instant::now() < until)
            .unwrap_or(false);

        match first_msg {
            WorkerMsg::EncodeMedia(first_job) => {
                const MAX_MEDIA_ITEMS: usize = 16;
                let mut jobs = Vec::with_capacity(max_b.min(MAX_MEDIA_ITEMS));
                let mut cur_imgs = first_job.images.len();
                let mut cur_auds = first_job.audios.len();
                jobs.push(first_job);

                // Drain immediately queued EncodeMedia jobs without waiting
                while jobs.len() < max_b && cur_imgs < MAX_MEDIA_ITEMS && cur_auds < MAX_MEDIA_ITEMS
                {
                    match rx.try_recv() {
                        Ok(WorkerMsg::EncodeMedia(job)) => {
                            coalescing_active = true;
                            concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                            if cur_imgs + job.images.len() <= MAX_MEDIA_ITEMS
                                && cur_auds + job.audios.len() <= MAX_MEDIA_ITEMS
                            {
                                cur_imgs += job.images.len();
                                cur_auds += job.audios.len();
                                jobs.push(job);
                            } else {
                                pending = Some(WorkerMsg::EncodeMedia(job));
                                break;
                            }
                        }
                        Ok(other) => {
                            coalescing_active = true;
                            concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                            pending = Some(other);
                            break;
                        }
                        Err(_) => break,
                    }
                }

                // Coalesce concurrent media bursts only when true concurrency is active
                let media_wait = wait_dur.min(Duration::from_micros(250));
                if coalescing_active
                    && pending.is_none()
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
                                concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                                if cur_imgs + job.images.len() <= MAX_MEDIA_ITEMS
                                    && cur_auds + job.audios.len() <= MAX_MEDIA_ITEMS
                                {
                                    cur_imgs += job.images.len();
                                    cur_auds += job.audios.len();
                                    jobs.push(job);
                                } else {
                                    pending = Some(WorkerMsg::EncodeMedia(job));
                                    break;
                                }
                            }
                            Ok(other) => {
                                concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                                pending = Some(other);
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
                if !rx.is_empty() {
                    concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                }
                continue;
            }
            WorkerMsg::Box(job) => {
                let res = engine.predict_box_preprocessed(
                    &job.state,
                    &job.question,
                    &job.image,
                    job.parse_json_state,
                );
                let _ = job.reply.send(res);
                if !rx.is_empty() {
                    concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                }
                continue;
            }
            WorkerMsg::ScoreMany(items) => {
                score_backlog.extend(items);
            }
        }

        if score_backlog.is_empty() {
            continue;
        }

        let mut batch = Vec::with_capacity(max_b);
        let mut cur_max_len = 0usize;
        let mut cur_sum_len = 0usize;

        drain_backlog_into_batch(
            &mut score_backlog,
            &mut batch,
            &mut cur_max_len,
            &mut cur_sum_len,
            max_b,
            max_toks,
            is_varlen,
        );

        // Drain any immediately queued ScoreMany messages without sleeping
        while score_backlog.is_empty() && batch.len() < max_b && pending.is_none() {
            match rx.try_recv() {
                Ok(WorkerMsg::ScoreMany(items)) => {
                    coalescing_active = true;
                    concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                    score_backlog.extend(items);
                    drain_backlog_into_batch(
                        &mut score_backlog,
                        &mut batch,
                        &mut cur_max_len,
                        &mut cur_sum_len,
                        max_b,
                        max_toks,
                        is_varlen,
                    );
                }
                Ok(other) => {
                    coalescing_active = true;
                    concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                    pending = Some(other);
                    break;
                }
                Err(_) => break,
            }
        }

        // Coalescing window ONLY when real C>=2 concurrency is active (0us sleep on C=1)
        if coalescing_active
            && score_backlog.is_empty()
            && pending.is_none()
            && batch.len() < max_b
            && !wait_dur.is_zero()
        {
            let deadline = Instant::now() + wait_dur;
            while score_backlog.is_empty()
                && batch.len() < max_b
                && pending.is_none()
                && Instant::now() < deadline
            {
                match rx.try_recv() {
                    Ok(WorkerMsg::ScoreMany(items)) => {
                        concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                        score_backlog.extend(items);
                        drain_backlog_into_batch(
                            &mut score_backlog,
                            &mut batch,
                            &mut cur_max_len,
                            &mut cur_sum_len,
                            max_b,
                            max_toks,
                            is_varlen,
                        );
                    }
                    Ok(other) => {
                        concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
                        pending = Some(other);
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

        // Group by (calibrate, use_vision, use_audio) so homogeneous batches run in a single GPU pass
        let mut groups: HashMap<(bool, bool, bool), Vec<BatchItem>> = HashMap::new();
        for item in batch {
            groups
                .entry((item.calibrate, item.pass.use_vision(), item.pass.use_audio()))
                .or_default()
                .push(item);
        }

        for ((calibrate, _, _), mut group) in groups {
            if group.is_empty() {
                continue;
            }
            group.sort_by_key(|it| it.pass.total_len());
            let passes: Vec<SequencePass> = group.iter().map(|it| it.pass.clone()).collect();
            match engine.score_batch(&passes, calibrate) {
                Ok(all_logits) => {
                    for (item, logits) in group.into_iter().zip(all_logits.into_iter()) {
                        let _ = item.reply.send(Ok(logits));
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for item in group {
                        let _ = item.reply.send(Err(anyhow!("{msg}")));
                    }
                }
            }
        }
        if !rx.is_empty() || !score_backlog.is_empty() || pending.is_some() {
            concurrent_until = Some(Instant::now() + CONCURRENT_COALESCE_WINDOW);
        }
    }
}
