use anyhow::{anyhow, Result};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use crate::model::HerbEngine;
use crate::render::SequencePass;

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

#[derive(Clone)]
pub struct DynamicBatcher {
    tx: mpsc::Sender<BatchItem>,
}

impl DynamicBatcher {
    pub fn spawn(engine: Arc<HerbEngine>, cfg: BatcherConfig) -> Self {
        let cap = cfg.queue_capacity.max(64);
        let (tx, rx) = mpsc::channel::<BatchItem>(cap);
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
                .send(BatchItem {
                    pass,
                    calibrate,
                    reply: reply_tx,
                })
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
    mut rx: mpsc::Receiver<BatchItem>,
    cfg: BatcherConfig,
    is_varlen: bool,
) {
    let max_b = cfg.max_batch_size.max(1);
    let max_toks = cfg.max_batch_tokens.max(1);
    let wait_dur = Duration::from_micros(cfg.batch_wait_us);
    let mut pending: Option<BatchItem> = None;

    loop {
        let first = match pending.take() {
            Some(item) => item,
            None => match rx.blocking_recv() {
                Some(item) => item,
                None => break,
            },
        };

        let first_len = first.pass.input_ids.len();
        let mut batch = Vec::with_capacity(max_b);
        batch.push(first);
        let mut cur_max_len = first_len;
        let mut cur_sum_len = first_len;

        // First drain any immediately queued items without sleeping
        while batch.len() < max_b {
            match rx.try_recv() {
                Ok(item) => {
                    let cand_len = item.pass.input_ids.len();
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
                        pending = Some(item);
                        break;
                    }
                }
                Err(_) => break,
            }
        }

        // Optional brief coalescing window for concurrent HTTP requests
        if pending.is_none() && batch.len() < max_b && !wait_dur.is_zero() {
            let deadline = Instant::now() + wait_dur;
            while batch.len() < max_b && Instant::now() < deadline {
                match rx.try_recv() {
                    Ok(item) => {
                        let cand_len = item.pass.input_ids.len();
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
                            pending = Some(item);
                            break;
                        }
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

        // Group by `calibrate` flag (in practice almost always uniform `true`)
        let mut cal_true = Vec::new();
        let mut cal_false = Vec::new();
        for item in batch {
            if item.calibrate {
                cal_true.push(item);
            } else {
                cal_false.push(item);
            }
        }

        for (mut group, calibrate) in [(cal_true, true), (cal_false, false)] {
            if group.is_empty() {
                continue;
            }
            group.sort_by_key(|it| it.pass.input_ids.len());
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
