#[cfg(feature = "flash-attn")]
use std::time::Instant;

#[cfg(feature = "flash-attn")]
use anyhow::Result;
#[cfg(feature = "flash-attn")]
use candle_core::{DType, Device};
#[cfg(feature = "flash-attn")]
use indexmap::IndexMap;
#[cfg(feature = "flash-attn")]
use serde_json::{json, Value};

#[cfg(feature = "flash-attn")]
use herb_serve::model::HerbEngine;
#[cfg(feature = "flash-attn")]
use herb_serve::render::{
    prepare_choice_passes, prepare_noul_passes, prepare_score_passes, softmax_f32, OverflowPolicy,
    SequencePass,
};

#[cfg(feature = "flash-attn")]
fn build_padded_state(tok: &herb_serve::render::TokenizerAdapter, target_tokens: usize, needle: Option<(&str, &str)>) -> Value {
    let filler_sentence = "Audit log entry: routine system heartbeat verified across regional cluster node with nominal latency and zero packet loss. ";
    let mut text = String::new();
    let unit_len = tok.encode_text(filler_sentence).unwrap().len().max(1);
    let n_units = (target_tokens / unit_len).max(1);
    match needle {
        None => {
            for _ in 0..n_units {
                text.push_str(filler_sentence);
            }
        }
        Some((pos, fact)) => {
            let insert_idx = match pos {
                "start" => 0,
                "middle" => n_units / 2,
                _ => n_units.saturating_sub(2),
            };
            for i in 0..n_units {
                if i == insert_idx {
                    text.push_str(fact);
                    text.push(' ');
                }
                text.push_str(filler_sentence);
            }
        }
    }
    json!({ "log": text })
}

#[cfg(feature = "flash-attn")]
fn make_4q_passes(
    tok: &herb_serve::render::TokenizerAdapter,
    state_ids: &[u32],
    max_seq_len: usize,
) -> Vec<SequencePass> {
    let mut crit_route = IndexMap::new();
    crit_route.insert("us_east".into(), Some(json!("Route to US-East")));
    crit_route.insert("eu_central".into(), Some(json!("Route to EU-Central")));
    crit_route.insert("us_west".into(), Some(json!("Route to US-West")));

    let mut crit_pay = IndexMap::new();
    crit_pay.insert("ach".into(), Some(json!("ACH bank transfer")));
    crit_pay.insert("card".into(), Some(json!("Credit card")));
    crit_pay.insert("check".into(), Some(json!("Paper check")));

    let score_crit = vec![
        json!({"0": "Low routine"}),
        json!({"1": "Minor review"}),
        json!({"2": "Elevated risk"}),
        json!({"3": "Critical escalation"}),
    ];

    let mut passes = Vec::new();
    let (_, p1) = prepare_noul_passes(
        tok,
        state_ids,
        Some(&json!("Is the invoice paid via EU-Central?")),
        Some(&json!("Paid and routed to EU-Central")),
        Some(&json!("Unpaid or different region")),
        max_seq_len,
        OverflowPolicy::Truncate,
    )
    .unwrap();
    passes.extend(p1);

    let (_, p2) = prepare_choice_passes(
        tok,
        state_ids,
        Some(&json!("Which region should handle this request?")),
        &crit_route,
        1,
        max_seq_len,
        OverflowPolicy::Truncate,
    )
    .unwrap();
    passes.extend(p2);

    let (_, p3) = prepare_choice_passes(
        tok,
        state_ids,
        Some(&json!("Which payment method was used?")),
        &crit_pay,
        1,
        max_seq_len,
        OverflowPolicy::Truncate,
    )
    .unwrap();
    passes.extend(p3);

    let (_, p4) = prepare_score_passes(
        tok,
        state_ids,
        Some(&json!("Rate the operational urgency")),
        &score_crit,
        max_seq_len,
        OverflowPolicy::Truncate,
    )
    .unwrap();
    passes.extend(p4);
    passes
}

#[cfg(feature = "flash-attn")]
fn tv_distance(p: &[f64], q: &[f64]) -> f64 {
    0.5 * p.iter().zip(q.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>()
}

#[cfg(feature = "flash-attn")]
fn argmax(p: &[f64]) -> usize {
    p.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[cfg(feature = "flash-attn")]
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[cfg(not(feature = "flash-attn"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("bench_shared_state_prefix requires --features cuda,flash-attn");
}

#[cfg(feature = "flash-attn")]
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .iter()
        .position(|a| a == "--model-dir")
        .and_then(|i| args.get(i + 1))
        .expect("Pass --model-dir <path>");

    let dev = Device::new_cuda(0)?;
    let engine = HerbEngine::load(model_dir, dev.clone(), DType::BF16, Some(32768), None, None, None, None, false)?;

    println!("=== 1. Latency Benchmark: 4x Bidirectional vs 1x State-Only Prefix KV (4Q, BF16 CUDA) ===");
    for &bucket in &[256usize, 2048, 8192, 32600] {
        let state_val = build_padded_state(&engine.tokenizer, bucket, None);
        let raw_state_ids = engine.tokenizer.encode_state(&state_val, true)?;
        let state_len = raw_state_ids.len().min(32600);
        let state_ids = &raw_state_ids[..state_len];

        let passes_4x = make_4q_passes(&engine.tokenizer, state_ids, 32768);
        let mut prefix_ids = Vec::with_capacity(1 + state_ids.len());
        if let Some(bos) = engine.tokenizer.bos_id {
            prefix_ids.push(bos);
        }
        prefix_ids.extend_from_slice(state_ids);
        let suffix_passes = make_4q_passes(&engine.tokenizer, &[], 32768)
            .into_iter()
            .map(|mut p| {
                // Strip BOS from suffix since BOS is in prefix_ids
                if engine.tokenizer.bos_id.is_some() && !p.input_ids.is_empty() {
                    p.input_ids.remove(0);
                    p.unpadded_len = p.input_ids.len();
                    p.q_span = (p.q_span.0 - 1, p.q_span.1 - 1);
                    for os in &mut p.o_spans {
                        *os = (os.0 - 1, os.1 - 1);
                    }
                }
                p
            })
            .collect::<Vec<_>>();

        // Warmup
        for _ in 0..2 {
            let _ = engine.score_batch(&passes_4x, true)?;
            let kv = engine.encode_state_prefix_kv(&prefix_ids)?;
            let _ = engine.score_batch_with_prefix_kv(&kv, &suffix_passes, true)?;
        }
        dev.synchronize()?;

        let mut t_4x = Vec::new();
        let mut t_1x_cold = Vec::new();
        let mut t_1x_warm = Vec::new();
        for _ in 0..7 {
            dev.synchronize()?;
            let s0 = Instant::now();
            let _ = engine.score_batch(&passes_4x, true)?;
            dev.synchronize()?;
            t_4x.push(s0.elapsed().as_secs_f64() * 1000.0);

            let s1 = Instant::now();
            let kv = engine.encode_state_prefix_kv(&prefix_ids)?;
            let _ = engine.score_batch_with_prefix_kv(&kv, &suffix_passes, true)?;
            dev.synchronize()?;
            t_1x_cold.push(s1.elapsed().as_secs_f64() * 1000.0);

            let s2 = Instant::now();
            let _ = engine.score_batch_with_prefix_kv(&kv, &suffix_passes, true)?;
            dev.synchronize()?;
            t_1x_warm.push(s2.elapsed().as_secs_f64() * 1000.0);
        }
        let m_4x = median(t_4x);
        let m_cold = median(t_1x_cold);
        let m_warm = median(t_1x_warm);
        println!(
            "bucket={bucket:5} (state_tok={:5}): 4x_bidir={:.2}ms | 1x_cold={:.2}ms ({:.2}x) | 1x_warm={:.2}ms ({:.2}x)",
            prefix_ids.len(),
            m_4x,
            m_cold,
            m_4x / m_cold,
            m_warm,
            m_4x / m_warm
        );
    }

    println!("\n=== 2. Quality Trade-Off (state <- Q blocked): 32K Needle Start/Middle/End ===");
    let fact = "CRITICAL UPDATE: Invoice INV-991 is PAID via ACH bank transfer and must route to EU-Central with low routine urgency (0).";
    for pos in ["start", "middle", "end"] {
        let state_val = build_padded_state(&engine.tokenizer, 32400, Some((pos, fact)));
        let raw_state_ids = engine.tokenizer.encode_state(&state_val, true)?;
        let state_len = raw_state_ids.len().min(32500);
        let state_ids = &raw_state_ids[..state_len];

        let passes_4x = make_4q_passes(&engine.tokenizer, state_ids, 32768);
        let mut prefix_ids = Vec::with_capacity(1 + state_ids.len());
        if let Some(bos) = engine.tokenizer.bos_id {
            prefix_ids.push(bos);
        }
        prefix_ids.extend_from_slice(state_ids);
        let suffix_passes = make_4q_passes(&engine.tokenizer, &[], 32768)
            .into_iter()
            .map(|mut p| {
                if engine.tokenizer.bos_id.is_some() && !p.input_ids.is_empty() {
                    p.input_ids.remove(0);
                    p.unpadded_len = p.input_ids.len();
                    p.q_span = (p.q_span.0 - 1, p.q_span.1 - 1);
                    for os in &mut p.o_spans {
                        *os = (os.0 - 1, os.1 - 1);
                    }
                }
                p
            })
            .collect::<Vec<_>>();

        let out_4x = engine.score_batch(&passes_4x, true)?;
        let kv = engine.encode_state_prefix_kv(&prefix_ids)?;
        let out_1x = engine.score_batch_with_prefix_kv(&kv, &suffix_passes, true)?;

        // Expected gold indices: Q0(Noul)=0(true), Q1(Route)=1(eu_central), Q2(Pay)=0(ach), Q3(Score)=0("0")
        let golds = [0usize, 1, 0, 0];
        let mut max_tv = 0.0f64;
        let mut flips = 0usize;
        let mut acc_4x = 0usize;
        let mut acc_1x = 0usize;
        for q_i in 0..4 {
            let p4 = softmax_f32(&out_4x[q_i]);
            let p1 = softmax_f32(&out_1x[q_i]);
            max_tv = max_tv.max(tv_distance(&p4, &p1));
            let a4 = argmax(&p4);
            let a1 = argmax(&p1);
            if a4 != a1 {
                flips += 1;
            }
            if a4 == golds[q_i] {
                acc_4x += 1;
            }
            if a1 == golds[q_i] {
                acc_1x += 1;
            }
        }
        println!(
            "needle={pos:6} (tok={:5}): 4x_acc={acc_4x}/4 | 1x_acc={acc_1x}/4 | flips={flips}/4 | max_tv={max_tv:.4}",
            prefix_ids.len()
        );
    }
    Ok(())
}
