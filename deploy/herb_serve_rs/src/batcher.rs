use anyhow::{anyhow, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use crate::media::PreprocessedImage;
use crate::model::box_head::BoxPrediction;
use crate::model::HerbEngine;
use crate::render::{MediaContext, SequencePass};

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
    Score(BatchItem),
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

    pub async fn submit_many(
        &self,
        passes: Vec<SequencePass>,
        calibrate: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if passes.is_empty() {
            return Ok(Vec::new());
        }
        let mut receivers = Vec::with_capacity(passes.len());
        for pass in passes {
            let (reply_tx, reply_rx) = oneshot::channel();
            self.tx
                .send(WorkerMsg::Score(BatchItem {
                    pass,
                    calibrate,
                    reply: reply_tx,
                }))
                .await
                .map_err(|_| anyhow!("inference batcher worker has shut down"))?;
            receivers.push(reply_rx);
        }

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

    loop {
        let first_msg = match pending.take() {
            Some(msg) => msg,
            None => match rx.blocking_recv() {
                Some(msg) => msg,
                None => break,
            },
        };

        let first = match first_msg {
            WorkerMsg::EncodeMedia(first_job) => {
                const MAX_MEDIA_ITEMS: usize = 16;
                let mut jobs = Vec::with_capacity(max_b.min(MAX_MEDIA_ITEMS));
                let mut cur_imgs = first_job.images.len();
                let mut cur_auds = first_job.audios.len();
                jobs.push(first_job);

                // Drain immediately queued EncodeMedia jobs without waiting
                while jobs.len() < max_b && cur_imgs < MAX_MEDIA_ITEMS && cur_auds < MAX_MEDIA_ITEMS {
                    match rx.try_recv() {
                        Ok(WorkerMsg::EncodeMedia(job)) => {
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
                            pending = Some(other);
                            break;
                        }
                        Err(_) => break,
                    }
                }

                // Brief coalescing window (<=250us) to batch concurrent media bursts
                let media_wait = wait_dur.min(Duration::from_micros(250));
                if pending.is_none()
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
                continue;
            }
            WorkerMsg::Score(item) => item,
        };

        let first_len = first.pass.total_len();
        let mut batch = Vec::with_capacity(max_b);
        batch.push(first);
        let mut cur_max_len = first_len;
        let mut cur_sum_len = first_len;

        // First drain any immediately queued Score items without sleeping
        while batch.len() < max_b {
            match rx.try_recv() {
                Ok(WorkerMsg::Score(item)) => {
                    let cand_len = item.pass.total_len();
                    if fits_token_budget(
                        batch.len(),
                        cur_max_len,
                        cur_sum_len,
                        cand_len,
                        max_toks,
                        is_varlen,
                    ) {
                        cur_max_len = cur_max_len.max(cand_len);
                        cur_sum_len += cand_len;
                        batch.push(item);
                    } else {
                        pending = Some(WorkerMsg::Score(item));
                        break;
                    }
                }
                Ok(other) => {
                    pending = Some(other);
                    break;
                }
                Err(_) => break,
            }
        }

        // Optional brief coalescing window for concurrent HTTP requests
        if pending.is_none() && batch.len() < max_b && !wait_dur.is_zero() {
            let deadline = Instant::now() + wait_dur;
            while batch.len() < max_b && Instant::now() < deadline {
                match rx.try_recv() {
                    Ok(WorkerMsg::Score(item)) => {
                        let cand_len = item.pass.total_len();
                        if fits_token_budget(
                            batch.len(),
                            cur_max_len,
                            cur_sum_len,
                            cand_len,
                            max_toks,
                            is_varlen,
                        ) {
                            cur_max_len = cur_max_len.max(cand_len);
                            cur_sum_len += cand_len;
                            batch.push(item);
                        } else {
                            pending = Some(WorkerMsg::Score(item));
                            break;
                        }
                    }
                    Ok(other) => {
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
    }
}
