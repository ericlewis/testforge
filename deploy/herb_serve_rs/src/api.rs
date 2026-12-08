use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::assets::{
    extract_assets_from_payload, extract_backtick_paths, find_referenced_asset_keys,
    inflate_zstd_limited, map_state_paths_to_asset_keys, normalize_question_media_refs,
    replace_asset_placeholders, ExtractedAssets, ZstdError, MAX_BODY_BYTES,
};
use crate::batcher::DynamicBatcher;
use crate::media::DecodedAudio;
use crate::model::box_head::BoxPrediction;
use crate::model::media_cache::{raw_audio_asset_key, raw_image_asset_key, raw_media_job_key};
use crate::model::{HerbEngine, SpanRequest};
use crate::render::{
    format_legacy_answer, format_systemone_answer, prepare_choice_passes_with_media,
    prepare_noul_passes_with_media, prepare_score_passes_from_map_with_media,
    prepare_score_passes_with_media, MediaContext, OverflowPolicy, PreparedQuestionMeta,
    SequencePass,
};

pub struct AppState {
    pub engine: Arc<HerbEngine>,
    pub batcher: DynamicBatcher,
    pub default_orders: usize,
    pub orders_margin: f32,
    pub orders_inline_max_tokens: usize,
    pub max_seq_len: usize,
    pub standard_max_seq_len: Option<usize>,
    pub long_context_max_seq_len: Option<usize>,
    pub on_overflow: OverflowPolicy,
    pub api_keys: Vec<String>,
    pub device_label: String,
    pub accel: crate::config::AccelConfig,
}

pub(crate) fn should_defer_adaptive_orders(
    orders: usize,
    orders_margin: f32,
    orders_inline_max_tokens: usize,
    total_pass_tokens: usize,
) -> bool {
    orders >= 2 && orders_margin > 0.0 && total_pass_tokens > orders_inline_max_tokens
}

const LONG_STATE_OFFLOAD_BYTES: usize = 16 * 1024;

/// Offloads BPE tokenization of large (`>= 16 KB`) rendered states onto Tokio's blocking pool
/// so 4k-16k long-context requests never starve the async reactor for concurrent HTTP traffic.
async fn encode_state_async(
    engine: &Arc<HerbEngine>,
    state: &Value,
    parse_json_state: bool,
) -> anyhow::Result<Vec<u32>> {
    let rendered = crate::render::render_state_text(state, parse_json_state);
    if rendered.len() >= LONG_STATE_OFFLOAD_BYTES {
        let eng = engine.clone();
        tokio::task::spawn_blocking(move || eng.tokenizer.encode_text(&rendered))
            .await
            .map_err(|e| anyhow::anyhow!("state tokenization join error: {e}"))?
    } else {
        engine.tokenizer.encode_text(&rendered)
    }
}

#[derive(Debug, Serialize)]
struct ValidationErrorItem {
    loc: Vec<Value>,
    msg: String,
    #[serde(rename = "type")]
    err_type: String,
}

fn loc_strs(parts: &[&str]) -> Vec<Value> {
    parts.iter().map(|s| Value::String((*s).to_string())).collect()
}

fn json_error(status: StatusCode, body: Value) -> Response {
    (status, Json(body)).into_response()
}

fn bad_request(msg: impl Into<String>) -> Response {
    json_error(StatusCode::BAD_REQUEST, serde_json::json!({ "detail": msg.into() }))
}

fn validation_error(errors: Vec<ValidationErrorItem>) -> Response {
    json_error(
        StatusCode::UNPROCESSABLE_ENTITY,
        serde_json::json!({ "detail": errors }),
    )
}

fn unauthorized() -> Response {
    let mut resp = json_error(
        StatusCode::UNAUTHORIZED,
        serde_json::json!({ "detail": "Invalid or missing Bearer API key." }),
    );
    resp.headers_mut().insert(
        header::WWW_AUTHENTICATE,
        HeaderValue::from_static("Bearer"),
    );
    resp
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_bearer_auth(headers: &HeaderMap, api_keys: &[String]) -> bool {
    if api_keys.is_empty() {
        return true;
    }
    let Some(raw) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let mut parts = raw.splitn(2, char::is_whitespace);
    let Some(scheme) = parts.next() else {
        return false;
    };
    let Some(token) = parts.next().map(str::trim) else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return false;
    }
    api_keys
        .iter()
        .any(|k| ct_eq(token.as_bytes(), k.as_bytes()))
}

fn is_content_value(v: &Value) -> bool {
    matches!(v, Value::String(_) | Value::Object(_) | Value::Array(_))
}

fn is_optional_content_value(v: &Value) -> bool {
    v.is_null() || is_content_value(v)
}

enum ParsedQuestion {
    Noul {
        instructions: Option<Value>,
        criteria_true: Option<Value>,
        criteria_false: Option<Value>,
    },
    Choice {
        instructions: Option<Value>,
        criteria: IndexMap<String, Option<Value>>,
    },
    Score {
        instructions: Option<Value>,
        criteria: Vec<Value>,
    },
    Box {
        instructions: Option<Value>,
    },
    Span {
        mode: String,
        target: Option<String>,
        instructions: String,
        labels: Option<IndexMap<String, String>>,
        threshold: f64,
        max_spans: usize,
        allow_overlap: bool,
    },
}

fn resolve_span_target_text(state: &Value, target: Option<&str>) -> Option<(String, String)> {
    match state {
        Value::String(s) => match target {
            None | Some("") => Some((String::new(), s.clone())),
            Some(_) => None,
        },
        Value::Object(_) => {
            let path = target.filter(|t| !t.is_empty())?;
            let mut cur = state;
            for part in path.split('.') {
                cur = cur.as_object()?.get(part)?;
            }
            cur.as_str().map(|s| (path.to_string(), s.to_string()))
        }
        _ => None,
    }
}

/// Build the full-bidirectional conditioning prefix for conditioned span modes
/// (`evidence` and `hallucination`), matching `_encode_conditioned_batch` in
/// `scripts/pilot_span_modes_all.py`. `pii` / `ner` return `None` so they encode
/// raw unescaped `target_text` directly (`[BOS] target_text [SEP]`).
fn build_span_context(
    mode: &str,
    instructions: &str,
    state: &Value,
    resolved_target: &str,
) -> Option<String> {
    let instr = instructions.trim();
    match mode {
        "evidence" => (!instr.is_empty()).then(|| instr.to_string()),
        "hallucination" => {
            let other_str = if let Value::Object(map) = state {
                let target_root = resolved_target.split('.').next().unwrap_or("");
                let mut parts: Vec<String> = Vec::new();
                for (k, v) in map {
                    if k == target_root {
                        continue;
                    }
                    match v {
                        Value::String(s) if !s.trim().is_empty() => parts.push(s.trim().to_string()),
                        Value::Null => {}
                        other => parts.push(crate::render::render_value(other)),
                    }
                }
                parts.join("\n")
            } else {
                String::new()
            };
            if !other_str.is_empty() {
                if instr.is_empty() {
                    Some(format!("Source document: {other_str}"))
                } else {
                    Some(format!("{instr}\nSource document: {other_str}"))
                }
            } else {
                (!instr.is_empty()).then(|| instr.to_string())
            }
        }
        _ => None,
    }
}

struct ValidatedSystemOne {
    model: Option<String>,
    adapter: Option<String>,
    state: Value,
    questions: IndexMap<String, ParsedQuestion>,
    question_adapters: IndexMap<String, Option<String>>,
    raw_questions: IndexMap<String, Value>,
    orders_override: Option<usize>,
    calibrate_override: Option<bool>,
    high_res_override: Option<bool>,
    max_patches_override: Option<usize>,
}

fn validate_systemone_request(
    root: &Value,
    strict: bool,
) -> Result<ValidatedSystemOne, Vec<ValidationErrorItem>> {
    let mut errs = Vec::new();
    let Some(obj) = root.as_object() else {
        errs.push(ValidationErrorItem {
            loc: loc_strs(&["body"]),
            msg: "Input should be a valid dictionary".into(),
            err_type: "dict_type".into(),
        });
        return Err(errs);
    };

    // model
    let model = match obj.get("model") {
        None => {
            if strict {
                errs.push(ValidationErrorItem {
                    loc: loc_strs(&["body", "model"]),
                    msg: "Field required".into(),
                    err_type: "missing".into(),
                });
            }
            None
        }
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::String(_)) => {
            errs.push(ValidationErrorItem {
                loc: loc_strs(&["body", "model"]),
                msg: "String should have at least 1 character".into(),
                err_type: "string_too_short".into(),
            });
            None
        }
        Some(_) => {
            errs.push(ValidationErrorItem {
                loc: loc_strs(&["body", "model"]),
                msg: "Input should be a valid string".into(),
                err_type: "string_type".into(),
            });
            None
        }
    };

    // adapter (optional top-level LoRA adapter name, e.g. "router")
    let adapter = match obj.get("adapter") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(Value::String(_)) => {
            errs.push(ValidationErrorItem {
                loc: loc_strs(&["body", "adapter"]),
                msg: "String should have at least 1 character".into(),
                err_type: "string_too_short".into(),
            });
            None
        }
        Some(_) => {
            errs.push(ValidationErrorItem {
                loc: loc_strs(&["body", "adapter"]),
                msg: "Input should be a valid string or null".into(),
                err_type: "string_type".into(),
            });
            None
        }
    };

    // state
    let state = match obj.get("state") {
        None => {
            errs.push(ValidationErrorItem {
                loc: loc_strs(&["body", "state"]),
                msg: "Field required".into(),
                err_type: "missing".into(),
            });
            Value::Null
        }
        Some(v) if is_content_value(v) => v.clone(),
        Some(_) => {
            errs.push(ValidationErrorItem {
                loc: loc_strs(&["body", "state"]),
                msg: "Input should be a string, object, or array".into(),
                err_type: "type_error".into(),
            });
            Value::Null
        }
    };

    // assets (image or audio)
    if let Some(assets_val) = obj.get("assets") {
        if !assets_val.is_null() {
            match assets_val.as_object() {
                None => errs.push(ValidationErrorItem {
                    loc: loc_strs(&["body", "assets"]),
                    msg: "Input should be a valid dictionary".into(),
                    err_type: "dict_type".into(),
                }),
                Some(amap) if amap.is_empty() => errs.push(ValidationErrorItem {
                    loc: loc_strs(&["body", "assets"]),
                    msg: "Dictionary should have at least 1 item after validation, not 0".into(),
                    err_type: "too_short".into(),
                }),
                Some(amap) => {
                    for (ak, av) in amap {
                        let Some(aobj) = av.as_object() else {
                            errs.push(ValidationErrorItem {
                                loc: vec![
                                    Value::String("body".into()),
                                    Value::String("assets".into()),
                                    Value::String(ak.clone()),
                                ],
                                msg: "Input should be a valid dictionary".into(),
                                err_type: "dict_type".into(),
                            });
                            continue;
                        };
                        let atype = aobj.get("type").and_then(|t| t.as_str());
                        match atype {
                            Some("image") => {
                                if let Some(fmt) = aobj.get("format").filter(|v| !v.is_null()) {
                                    if !matches!(
                                        fmt.as_str(),
                                        Some("png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp")
                                    ) {
                                        errs.push(ValidationErrorItem {
                                            loc: vec![
                                                Value::String("body".into()),
                                                Value::String("assets".into()),
                                                Value::String(ak.clone()),
                                                Value::String("format".into()),
                                            ],
                                            msg: "Input should be 'png', 'jpg', 'jpeg', 'webp', 'gif', or 'bmp'".into(),
                                            err_type: "literal_error".into(),
                                        });
                                    }
                                }
                            }
                            Some("audio") => {
                                // Audio assets accept data_base64, part, or array + optional format/sampling_rate
                            }
                            _ => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("assets".into()),
                                        Value::String(ak.clone()),
                                        Value::String("type".into()),
                                    ],
                                    msg: "Input should be 'image' or 'audio'".into(),
                                    err_type: "literal_error".into(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // questions
    let mut parsed_questions: IndexMap<String, ParsedQuestion> = IndexMap::new();
    let mut question_adapters: IndexMap<String, Option<String>> = IndexMap::new();
    let mut raw_questions: IndexMap<String, Value> = IndexMap::new();
    match obj.get("questions") {
        None => errs.push(ValidationErrorItem {
            loc: loc_strs(&["body", "questions"]),
            msg: "Field required".into(),
            err_type: "missing".into(),
        }),
        Some(Value::Object(qmap)) if qmap.is_empty() => errs.push(ValidationErrorItem {
            loc: loc_strs(&["body", "questions"]),
            msg: "Dictionary should have at least 1 item after validation, not 0".into(),
            err_type: "too_short".into(),
        }),
        Some(Value::Object(qmap)) => {
            for (qid, qv) in qmap {
                raw_questions.insert(qid.clone(), qv.clone());
                let Some(qobj) = qv.as_object() else {
                    errs.push(ValidationErrorItem {
                        loc: vec![
                            Value::String("body".into()),
                            Value::String("questions".into()),
                            Value::String(qid.clone()),
                        ],
                        msg: "Input should be a valid dictionary".into(),
                        err_type: "dict_type".into(),
                    });
                    continue;
                };

                let raw_type = qobj.get("type").and_then(|v| v.as_str());
                let norm_type = if !strict && raw_type == Some("verify") {
                    Some("noul")
                } else {
                    raw_type
                };

                let q_adapter = match qobj.get("adapter") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
                    Some(Value::String(_)) => {
                        errs.push(ValidationErrorItem {
                            loc: vec![
                                Value::String("body".into()),
                                Value::String("questions".into()),
                                Value::String(qid.clone()),
                                Value::String("adapter".into()),
                            ],
                            msg: "String should have at least 1 character".into(),
                            err_type: "string_too_short".into(),
                        });
                        None
                    }
                    Some(_) => {
                        errs.push(ValidationErrorItem {
                            loc: vec![
                                Value::String("body".into()),
                                Value::String("questions".into()),
                                Value::String(qid.clone()),
                                Value::String("adapter".into()),
                            ],
                            msg: "Input should be a valid string or null".into(),
                            err_type: "string_type".into(),
                        });
                        None
                    }
                };
                question_adapters.insert(qid.clone(), q_adapter);

                let instructions = match qobj.get("instructions").or_else(|| {
                    if !strict {
                        qobj.get("question")
                    } else {
                        None
                    }
                }) {
                    None | Some(Value::Null) => None,
                    Some(v) if is_content_value(v) => Some(v.clone()),
                    Some(_) => {
                        errs.push(ValidationErrorItem {
                            loc: vec![
                                Value::String("body".into()),
                                Value::String("questions".into()),
                                Value::String(qid.clone()),
                                Value::String("instructions".into()),
                            ],
                            msg: "Input should be a string, object, array, or null".into(),
                            err_type: "type_error".into(),
                        });
                        None
                    }
                };

                match norm_type {
                    Some("noul") => {
                        let mut c_true = None;
                        let mut c_false = None;
                        if let Some(cv) = qobj.get("criteria") {
                            if !cv.is_null() {
                                match cv.as_object() {
                                    None => errs.push(ValidationErrorItem {
                                        loc: vec![
                                            Value::String("body".into()),
                                            Value::String("questions".into()),
                                            Value::String(qid.clone()),
                                            Value::String("noul".into()),
                                            Value::String("criteria".into()),
                                        ],
                                        msg: "Input should be a valid dictionary".into(),
                                        err_type: "dict_type".into(),
                                    }),
                                    Some(cmap) => {
                                        for (ck, val) in cmap {
                                            if ck != "true" && ck != "false" {
                                                errs.push(ValidationErrorItem {
                                                    loc: vec![
                                                        Value::String("body".into()),
                                                        Value::String("questions".into()),
                                                        Value::String(qid.clone()),
                                                        Value::String("noul".into()),
                                                        Value::String("criteria".into()),
                                                        Value::String(ck.clone()),
                                                    ],
                                                    msg: "Extra inputs are not permitted".into(),
                                                    err_type: "extra_forbidden".into(),
                                                });
                                            } else if !is_optional_content_value(val) {
                                                errs.push(ValidationErrorItem {
                                                    loc: vec![
                                                        Value::String("body".into()),
                                                        Value::String("questions".into()),
                                                        Value::String(qid.clone()),
                                                        Value::String("noul".into()),
                                                        Value::String("criteria".into()),
                                                        Value::String(ck.clone()),
                                                    ],
                                                    msg: "Input should be a string, object, array, or null".into(),
                                                    err_type: "type_error".into(),
                                                });
                                            } else if ck == "true" && !val.is_null() {
                                                c_true = Some(val.clone());
                                            } else if ck == "false" && !val.is_null() {
                                                c_false = Some(val.clone());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        parsed_questions.insert(
                            qid.clone(),
                            ParsedQuestion::Noul {
                                instructions,
                                criteria_true: c_true,
                                criteria_false: c_false,
                            },
                        );
                    }
                    Some("choice") => {
                        let crit_val = qobj.get("criteria").or_else(|| {
                            if !strict {
                                qobj.get("options")
                            } else {
                                None
                            }
                        });
                        match crit_val {
                            None => errs.push(ValidationErrorItem {
                                loc: vec![
                                    Value::String("body".into()),
                                    Value::String("questions".into()),
                                    Value::String(qid.clone()),
                                    Value::String("choice".into()),
                                    Value::String("criteria".into()),
                                ],
                                msg: "Field required".into(),
                                err_type: "missing".into(),
                            }),
                            Some(Value::Object(cmap)) if cmap.is_empty() => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("choice".into()),
                                        Value::String("criteria".into()),
                                    ],
                                    msg: "Dictionary should have at least 1 item".into(),
                                    err_type: "too_short".into(),
                                })
                            }
                            Some(Value::Object(cmap)) if cmap.len() > 255 => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("choice".into()),
                                        Value::String("criteria".into()),
                                    ],
                                    msg: "Dictionary should have at most 255 items".into(),
                                    err_type: "too_long".into(),
                                })
                            }
                            Some(Value::Object(cmap)) => {
                                let mut out_map = IndexMap::with_capacity(cmap.len());
                                for (k, v) in cmap {
                                    if !is_optional_content_value(v) {
                                        errs.push(ValidationErrorItem {
                                            loc: vec![
                                                Value::String("body".into()),
                                                Value::String("questions".into()),
                                                Value::String(qid.clone()),
                                                Value::String("choice".into()),
                                                Value::String("criteria".into()),
                                                Value::String(k.clone()),
                                            ],
                                            msg: "Input should be a string, object, array, or null".into(),
                                            err_type: "type_error".into(),
                                        });
                                    } else {
                                        out_map.insert(
                                            k.clone(),
                                            if v.is_null() { None } else { Some(v.clone()) },
                                        );
                                    }
                                }
                                parsed_questions.insert(
                                    qid.clone(),
                                    ParsedQuestion::Choice {
                                        instructions,
                                        criteria: out_map,
                                    },
                                );
                            }
                            Some(_) => errs.push(ValidationErrorItem {
                                loc: vec![
                                    Value::String("body".into()),
                                    Value::String("questions".into()),
                                    Value::String(qid.clone()),
                                    Value::String("choice".into()),
                                    Value::String("criteria".into()),
                                ],
                                msg: "Input should be a valid dictionary".into(),
                                err_type: "dict_type".into(),
                            }),
                        }
                    }
                    Some("score") => {
                        let crit_val = qobj.get("criteria").or_else(|| {
                            if !strict {
                                qobj.get("levels")
                            } else {
                                None
                            }
                        });
                        match crit_val {
                            None => errs.push(ValidationErrorItem {
                                loc: vec![
                                    Value::String("body".into()),
                                    Value::String("questions".into()),
                                    Value::String(qid.clone()),
                                    Value::String("score".into()),
                                    Value::String("criteria".into()),
                                ],
                                msg: "Field required".into(),
                                err_type: "missing".into(),
                            }),
                            Some(Value::Array(arr)) if arr.is_empty() => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("score".into()),
                                        Value::String("criteria".into()),
                                    ],
                                    msg: "List should have at least 1 item".into(),
                                    err_type: "too_short".into(),
                                })
                            }
                            Some(Value::Array(arr)) if arr.len() > 10 => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("score".into()),
                                        Value::String("criteria".into()),
                                    ],
                                    msg: "List should have at most 10 items".into(),
                                    err_type: "too_long".into(),
                                })
                            }
                            Some(Value::Array(arr)) => {
                                let mut items = Vec::with_capacity(arr.len());
                                for (idx, item) in arr.iter().enumerate() {
                                    if !is_content_value(item) {
                                        errs.push(ValidationErrorItem {
                                            loc: vec![
                                                Value::String("body".into()),
                                                Value::String("questions".into()),
                                                Value::String(qid.clone()),
                                                Value::String("score".into()),
                                                Value::String("criteria".into()),
                                                Value::from(idx),
                                            ],
                                            msg: "Input should be a string, object, or array".into(),
                                            err_type: "type_error".into(),
                                        });
                                    } else {
                                        items.push(item.clone());
                                    }
                                }
                                parsed_questions.insert(
                                    qid.clone(),
                                    ParsedQuestion::Score {
                                        instructions,
                                        criteria: items,
                                    },
                                );
                            }
                            Some(_) => errs.push(ValidationErrorItem {
                                loc: vec![
                                    Value::String("body".into()),
                                    Value::String("questions".into()),
                                    Value::String(qid.clone()),
                                    Value::String("score".into()),
                                    Value::String("criteria".into()),
                                ],
                                msg: "Input should be a valid list".into(),
                                err_type: "list_type".into(),
                            }),
                        }
                    }
                    Some("box") => {
                        parsed_questions.insert(qid.clone(), ParsedQuestion::Box { instructions });
                    }
                    Some("span") => {
                        let mode = match qobj.get("mode") {
                            None | Some(Value::Null) => "custom".to_string(),
                            Some(Value::String(m))
                                if matches!(
                                    m.as_str(),
                                    "ner" | "pii" | "evidence" | "hallucination" | "custom"
                                ) =>
                            {
                                m.clone()
                            }
                            Some(Value::String(_)) => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("mode".into()),
                                    ],
                                    msg: "Input should be 'ner', 'pii', 'evidence', 'hallucination', or 'custom'".into(),
                                    err_type: "literal_error".into(),
                                });
                                "custom".to_string()
                            }
                            Some(_) => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("mode".into()),
                                    ],
                                    msg: "Input should be a valid string".into(),
                                    err_type: "string_type".into(),
                                });
                                "custom".to_string()
                            }
                        };

                        let target = match qobj.get("target") {
                            None | Some(Value::Null) => None,
                            Some(Value::String(t)) => Some(t.clone()),
                            Some(_) => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("target".into()),
                                    ],
                                    msg: "Input should be a valid string".into(),
                                    err_type: "string_type".into(),
                                });
                                None
                            }
                        };

                        let span_instructions = match &instructions {
                            None => {
                                if strict {
                                    errs.push(ValidationErrorItem {
                                        loc: vec![
                                            Value::String("body".into()),
                                            Value::String("questions".into()),
                                            Value::String(qid.clone()),
                                            Value::String("instructions".into()),
                                        ],
                                        msg: "Field required".into(),
                                        err_type: "missing".into(),
                                    });
                                }
                                String::new()
                            }
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => {
                                if strict {
                                    errs.push(ValidationErrorItem {
                                        loc: vec![
                                            Value::String("body".into()),
                                            Value::String("questions".into()),
                                            Value::String(qid.clone()),
                                            Value::String("instructions".into()),
                                        ],
                                        msg: "Input should be a valid string".into(),
                                        err_type: "string_type".into(),
                                    });
                                    String::new()
                                } else {
                                    crate::render::render_value(other)
                                }
                            }
                        };

                        let labels = match qobj.get("labels") {
                            None | Some(Value::Null) => None,
                            Some(Value::Object(lmap)) => {
                                let mut out = IndexMap::with_capacity(lmap.len());
                                for (lk, lv) in lmap {
                                    if let Some(ls) = lv.as_str() {
                                        out.insert(lk.clone(), ls.to_string());
                                    } else {
                                        errs.push(ValidationErrorItem {
                                            loc: vec![
                                                Value::String("body".into()),
                                                Value::String("questions".into()),
                                                Value::String(qid.clone()),
                                                Value::String("labels".into()),
                                                Value::String(lk.clone()),
                                            ],
                                            msg: "Input should be a valid string".into(),
                                            err_type: "string_type".into(),
                                        });
                                    }
                                }
                                Some(out)
                            }
                            Some(_) => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("labels".into()),
                                    ],
                                    msg: "Input should be a valid dictionary".into(),
                                    err_type: "dict_type".into(),
                                });
                                None
                            }
                        };

                        let threshold = match qobj.get("threshold") {
                            None | Some(Value::Null) => 0.5,
                            Some(v) => match v.as_f64() {
                                Some(t) if (0.05..=0.99).contains(&t) => t,
                                Some(_) => {
                                    errs.push(ValidationErrorItem {
                                        loc: vec![
                                            Value::String("body".into()),
                                            Value::String("questions".into()),
                                            Value::String(qid.clone()),
                                            Value::String("threshold".into()),
                                        ],
                                        msg: "Input should be between 0.05 and 0.99".into(),
                                        err_type: "value_error".into(),
                                    });
                                    0.5
                                }
                                None => {
                                    errs.push(ValidationErrorItem {
                                        loc: vec![
                                            Value::String("body".into()),
                                            Value::String("questions".into()),
                                            Value::String(qid.clone()),
                                            Value::String("threshold".into()),
                                        ],
                                        msg: "Input should be a valid number".into(),
                                        err_type: "float_type".into(),
                                    });
                                    0.5
                                }
                            },
                        };

                        let max_spans = match qobj.get("max_spans") {
                            None | Some(Value::Null) => 32,
                            Some(v) => match v.as_u64() {
                                Some(n) if (1..=64).contains(&n) => n as usize,
                                Some(_) => {
                                    errs.push(ValidationErrorItem {
                                        loc: vec![
                                            Value::String("body".into()),
                                            Value::String("questions".into()),
                                            Value::String(qid.clone()),
                                            Value::String("max_spans".into()),
                                        ],
                                        msg: "Input should be between 1 and 64".into(),
                                        err_type: "value_error".into(),
                                    });
                                    32
                                }
                                None => {
                                    errs.push(ValidationErrorItem {
                                        loc: vec![
                                            Value::String("body".into()),
                                            Value::String("questions".into()),
                                            Value::String(qid.clone()),
                                            Value::String("max_spans".into()),
                                        ],
                                        msg: "Input should be a valid integer".into(),
                                        err_type: "int_type".into(),
                                    });
                                    32
                                }
                            },
                        };

                        let allow_overlap = match qobj.get("allow_overlap") {
                            None | Some(Value::Null) => false,
                            Some(Value::Bool(b)) => *b,
                            Some(_) => {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("questions".into()),
                                        Value::String(qid.clone()),
                                        Value::String("allow_overlap".into()),
                                    ],
                                    msg: "Input should be a valid boolean".into(),
                                    err_type: "bool_type".into(),
                                });
                                false
                            }
                        };

                        if !state.is_null() && resolve_span_target_text(&state, target.as_deref()).is_none() {
                            errs.push(ValidationErrorItem {
                                loc: vec![
                                    Value::String("body".into()),
                                    Value::String("questions".into()),
                                    Value::String(qid.clone()),
                                    Value::String("target".into()),
                                ],
                                msg: "Span 'target' is required when 'state' is an object and must resolve to a string value".into(),
                                err_type: "value_error".into(),
                            });
                        }

                        parsed_questions.insert(
                            qid.clone(),
                            ParsedQuestion::Span {
                                mode,
                                target,
                                instructions: span_instructions,
                                labels,
                                threshold,
                                max_spans,
                                allow_overlap,
                            },
                        );
                    }
                    _ => {
                        errs.push(ValidationErrorItem {
                            loc: vec![
                                Value::String("body".into()),
                                Value::String("questions".into()),
                                Value::String(qid.clone()),
                            ],
                            msg: "Input tag does not match any of 'noul', 'choice', 'score', 'box', 'span'"
                                .into(),
                            err_type: "union_tag_invalid".into(),
                        });
                    }
                }
            }
        }
        Some(_) => errs.push(ValidationErrorItem {
            loc: loc_strs(&["body", "questions"]),
            msg: "Input should be a valid dictionary".into(),
            err_type: "dict_type".into(),
        }),
    }

    if !errs.is_empty() {
        return Err(errs);
    }

    let orders_override = if !strict {
        obj.get("orders").and_then(|v| v.as_u64()).map(|n| n as usize)
    } else {
        None
    };
    let calibrate_override = if !strict {
        obj.get("calibrate").and_then(|v| v.as_bool())
    } else {
        None
    };
    let high_res_override = obj.get("high_res").and_then(|v| v.as_bool());
    let max_patches_override = obj
        .get("max_patches")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    Ok(ValidatedSystemOne {
        model,
        adapter,
        state,
        questions: parsed_questions,
        question_adapters,
        raw_questions,
        orders_override,
        calibrate_override,
        high_res_override,
        max_patches_override,
    })
}

fn format_box_answer(pred: &BoxPrediction, strict: bool) -> Value {
    let box_coords = serde_json::json!({
        "top": pred.top,
        "bottom": pred.bottom,
        "left": pred.left,
        "right": pred.right,
    });
    if strict {
        serde_json::json!({
            "type": "box",
            "box": box_coords,
            "confidence": pred.confidence,
        })
    } else {
        serde_json::json!({
            "type": "box",
            "box": box_coords,
            "top": pred.top,
            "left": pred.left,
            "bottom": pred.bottom,
            "right": pred.right,
            "confidence": pred.confidence,
            "input_tokens": pred.input_tokens,
        })
    }
}

#[derive(Default)]
struct RequestTimings {
    parse_ms: f64,
    decode_ms: f64,
    media_pre_ms: f64,
    media_enc_ms: f64,
    queue_ms: f64,
    infer_ms: f64,
}

fn logit_top2_margin(logits: &[f32]) -> Option<f32> {
    if logits.len() < 2 {
        return None;
    }
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &v in logits {
        if v > top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    if top1.is_finite() && top2.is_finite() {
        Some(top1 - top2)
    } else {
        None
    }
}

fn has_canvas_preposition_before(haystack: &str, key: &str) -> bool {
    if key.is_empty() {
        return false;
    }
    let mut search_start = 0usize;
    while let Some(rel) = haystack[search_start..].find(key) {
        let pos = search_start + rel;
        let prefix = haystack[..pos]
            .trim_end()
            .trim_end_matches(|c| matches!(c, '<' | '`' | '"' | '\''))
            .trim_end();
        let word_start = prefix
            .rfind(|c: char| !c.is_ascii_alphabetic())
            .map(|i| i + 1)
            .unwrap_or(0);
        let word = &prefix[word_start..];
        if matches!(
            word.to_ascii_lowercase().as_str(),
            "in" | "inside" | "within" | "on" | "onto" | "across"
        ) {
            return true;
        }
        search_start = pos + key.len();
    }
    false
}

/// Select the target scene image key (the coordinate canvas to localize in) and any distinct
/// visual query exemplar keys referenced in `instructions` (e.g. `state: "<shelf_liquids>"`,
/// `instructions: "Where is <water_molecule>?"` -> target `"shelf_liquids"`, exemplars `["water_molecule"]`).
fn select_box_target_and_exemplars(
    raw_instr: &Value,
    img_keys: &[String],
    state_img_keys: &[String],
    shared_img_keys: &[String],
    state_path_to_img_keys: &HashMap<String, Vec<String>>,
    leaf_to_img_paths: &HashMap<String, Vec<String>>,
) -> (String, Vec<String>) {
    let direct_hits = find_referenced_asset_keys(raw_instr, img_keys);
    let state_set: HashSet<&str> = state_img_keys.iter().map(String::as_str).collect();
    let instr_text = match raw_instr {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };

    // 1. If instructions explicitly reference a key that is ALSO in `state` (e.g. "Locate dog in <img2>"
    //    when state has both <img1> and <img2>), that key selects which scene canvas to localize in.
    let mut target_key: Option<String> = direct_hits
        .iter()
        .find(|k| state_set.contains(k.as_str()))
        .cloned();

    // 2. If instructions explicitly target a question-local image via a canvas preposition
    //    (e.g. "the dog in 77b0d4a1-poster" or "project onto <jev_ph>"), honor that target canvas.
    if target_key.is_none() {
        target_key = direct_hits
            .iter()
            .find(|k| has_canvas_preposition_before(&instr_text, k))
            .cloned();
    }

    // 3. Otherwise check backtick state-path references (e.g. "Locate cat in `photo`").
    if target_key.is_none() {
        for b_ref in extract_backtick_paths(raw_instr) {
            if let Some(hits) = state_path_to_img_keys.get(&b_ref) {
                if let Some(first) = hits.first() {
                    target_key = Some(first.clone());
                    break;
                }
            }
            if let Some(matches) = leaf_to_img_paths.get(&b_ref) {
                if matches.len() == 1 {
                    if let Some(first) =
                        state_path_to_img_keys.get(&matches[0]).and_then(|v| v.first())
                    {
                        target_key = Some(first.clone());
                        break;
                    }
                }
            }
        }
    }

    // 4. If `state` contains scene image(s) and `instructions` only mentions distinct visual exemplar(s)
    //    (e.g. `state: "<shelf_liquids>"`, `instructions: "Where is <water_molecule>?"`),
    //    keep the `state` image as the target canvas and treat distinct instruction images as exemplars.
    let chosen_key = target_key
        .or_else(|| state_img_keys.first().cloned())
        .or_else(|| direct_hits.first().cloned())
        .or_else(|| shared_img_keys.first().cloned())
        .or_else(|| img_keys.first().cloned())
        .unwrap();

    let exemplars: Vec<String> = direct_hits
        .into_iter()
        .filter(|k| k != &chosen_key)
        .collect();
    (chosen_key, exemplars)
}

fn attach_server_timing(mut resp: Response, req_start: Instant, t: &RequestTimings) -> Response {
    let total_ms = req_start.elapsed().as_secs_f64() * 1000.0;
    let val = format!(
        "parse;dur={:.2}, decode;dur={:.2}, media_pre;dur={:.2}, media_enc;dur={:.2}, queue;dur={:.2}, infer;dur={:.2}, total;dur={:.2}",
        t.parse_ms, t.decode_ms, t.media_pre_ms, t.media_enc_ms, t.queue_ms, t.infer_ms, total_ms
    );
    if let Ok(hv) = HeaderValue::from_str(&val) {
        resp.headers_mut()
            .insert(header::HeaderName::from_static("server-timing"), hv);
    }
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// Check if an incoming HTTP request opts out of persistent cross-request caching (`no-store`).
fn request_disallows_cache(headers: &HeaderMap, payload: Option<&Value>) -> bool {
    let header_no_store = headers.get_all(header::CACHE_CONTROL).iter().any(|val| {
        val.to_str()
            .map(|s| {
                s.split(',')
                    .any(|dir| dir.trim().eq_ignore_ascii_case("no-store"))
            })
            .unwrap_or(false)
    });
    let body_no_store = payload
        .and_then(|v| v.get("no_store"))
        .and_then(|v| v.as_bool())
        == Some(true);
    header_no_store || body_no_store
}

/// Request-scoped ephemeral media pool guaranteeing intra-request deduplication across all
/// R4 question groups and `box` questions even when `no_store` disables cross-request LRU storage,
/// and retiring CUDA-backed `MediaContext` handles back to the GPU worker thread on drop.
struct RequestMediaPool {
    no_store: bool,
    local: HashMap<[u8; 32], Arc<MediaContext>>,
    retired: Vec<Arc<MediaContext>>,
    batcher: DynamicBatcher,
}

impl RequestMediaPool {
    fn new(no_store: bool, batcher: DynamicBatcher) -> Self {
        Self {
            no_store,
            local: HashMap::new(),
            retired: Vec::new(),
            batcher,
        }
    }
}

impl Drop for RequestMediaPool {
    fn drop(&mut self) {
        let mut ctxs: Vec<Arc<MediaContext>> =
            std::mem::take(&mut self.local).into_values().collect();
        ctxs.append(&mut self.retired);
        self.batcher.retire_media(ctxs);
    }
}

fn compose_eg2_media_context(
    imgs: &[Arc<MediaContext>],
    auds: &[Arc<MediaContext>],
) -> Option<Arc<MediaContext>> {
    if imgs.is_empty() && auds.is_empty() {
        return None;
    }
    let mut vis_grids = Vec::with_capacity(imgs.len());
    let mut vis_proj_shapes = Vec::with_capacity(imgs.len());
    let mut eg2_image_embeds = Vec::with_capacity(imgs.len());
    for m in imgs {
        if let Some(ref vg) = m.vis_grids {
            vis_grids.extend(vg.iter().cloned());
        }
        if let Some(ref vp) = m.vis_proj_shapes {
            vis_proj_shapes.extend(vp.iter().cloned());
        }
        eg2_image_embeds.extend(m.eg2_image_embeds.iter().cloned());
    }
    let mut eg2_audio_embeds = Vec::with_capacity(auds.len());
    for m in auds {
        eg2_audio_embeds.extend(m.eg2_audio_embeds.iter().cloned());
    }
    Some(Arc::new(MediaContext {
        prefix: None,
        prefix_len: 0,
        vis_grids: (!vis_grids.is_empty()).then_some(vis_grids),
        vis_proj_shapes: (!vis_proj_shapes.is_empty()).then_some(vis_proj_shapes),
        vis_pooled: None,
        box_static_feats: Arc::new(std::sync::OnceLock::new()),
        aud_seq: None,
        eg2_image_embeds,
        eg2_audio_embeds,
        use_vision: !imgs.is_empty(),
        use_audio: !auds.is_empty(),
    }))
}

#[allow(clippy::too_many_arguments)]
async fn preprocess_and_encode_media_eg2_pool(
    state: &Arc<AppState>,
    images: Vec<Vec<u8>>,
    audios: Vec<DecodedAudio>,
    patch_size: usize,
    patch_cap: usize,
    exemplar_cap: usize,
    exemplars_default_res: bool,
    pool: &mut RequestMediaPool,
    timings: &mut RequestTimings,
) -> Result<Option<Arc<MediaContext>>, Response> {
    let persistent_lru = !pool.no_store && state.engine.media_cache.is_enabled();

    let mut img_slots: Vec<([u8; 32], Option<Arc<MediaContext>>)> = Vec::with_capacity(images.len());
    let mut missing_imgs: Vec<([u8; 32], Vec<u8>, usize)> = Vec::new();
    let mut queued_img_keys: HashSet<[u8; 32]> = HashSet::new();

    for (idx, bytes) in images.into_iter().enumerate() {
        let cap = if exemplars_default_res && idx > 0 {
            exemplar_cap
        } else {
            patch_cap
        };
        let key = raw_image_asset_key(&bytes, patch_size, cap);
        let hit = if let Some(m) = pool.local.get(&key) {
            Some(m.clone())
        } else if persistent_lru {
            if let Some(m) = state.engine.media_cache.get(&key) {
                pool.local.insert(key, m.clone());
                Some(m)
            } else {
                None
            }
        } else {
            None
        };
        if hit.is_none() && queued_img_keys.insert(key) {
            missing_imgs.push((key, bytes, cap));
        }
        img_slots.push((key, hit));
    }

    let mut aud_slots: Vec<([u8; 32], Option<Arc<MediaContext>>)> = Vec::with_capacity(audios.len());
    let mut missing_auds: Vec<([u8; 32], DecodedAudio)> = Vec::new();
    let mut queued_aud_keys: HashSet<[u8; 32]> = HashSet::new();

    for clip in audios {
        let key = raw_audio_asset_key(&clip);
        let hit = if let Some(m) = pool.local.get(&key) {
            Some(m.clone())
        } else if persistent_lru {
            if let Some(m) = state.engine.media_cache.get(&key) {
                pool.local.insert(key, m.clone());
                Some(m)
            } else {
                None
            }
        } else {
            None
        };
        if hit.is_none() && queued_aud_keys.insert(key) {
            missing_auds.push((key, clip));
        }
        aud_slots.push((key, hit));
    }

    if !missing_imgs.is_empty() || !missing_auds.is_empty() {
        let t_pre = Instant::now();
        let engine_pre = state.engine.clone();
        let pre_res = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let mut pre_imgs = Vec::with_capacity(missing_imgs.len());
            for (k, bytes, cap) in missing_imgs {
                pre_imgs.push((k, engine_pre.preprocess_raw_image(&bytes, cap)?));
            }
            let mut pre_auds = Vec::with_capacity(missing_auds.len());
            for (k, clip) in missing_auds {
                pre_auds.push((k, engine_pre.preprocess_raw_audio(&clip.samples_16k)?));
            }
            Ok((pre_imgs, pre_auds))
        })
        .await
        .map_err(|e| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({ "detail": format!("Media preprocessing join error: {e}") }),
            )
        })?;
        timings.media_pre_ms += t_pre.elapsed().as_secs_f64() * 1000.0;

        let (pre_imgs, pre_auds) = match pre_res {
            Ok(v) => v,
            Err(e) => return Err(bad_request(format!("Invalid media payload: {e}"))),
        };

        let t_enc = Instant::now();
        for (k, pre_im) in pre_imgs {
            let cache_k = persistent_lru.then_some(k);
            let ctx = state
                .batcher
                .encode_media_cached(vec![pre_im], Vec::new(), cache_k)
                .await
                .map_err(|e| {
                    json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({ "detail": format!("Media encoding error: {e}") }),
                    )
                })?
                .ok_or_else(|| {
                    json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({ "detail": "Empty vision MediaContext" }),
                    )
                })?;
            pool.local.insert(k, ctx);
        }
        for (k, pre_au) in pre_auds {
            let cache_k = persistent_lru.then_some(k);
            let ctx = state
                .batcher
                .encode_media_cached(Vec::new(), vec![pre_au], cache_k)
                .await
                .map_err(|e| {
                    json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({ "detail": format!("Media encoding error: {e}") }),
                    )
                })?
                .ok_or_else(|| {
                    json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({ "detail": "Empty audio MediaContext" }),
                    )
                })?;
            pool.local.insert(k, ctx);
        }
        timings.media_enc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;
    }

    let img_ctxs: Vec<Arc<MediaContext>> = img_slots
        .into_iter()
        .map(|(k, cached)| {
            cached
                .or_else(|| pool.local.get(&k).cloned())
                .expect("encoded image asset missing from request pool")
        })
        .collect();
    let aud_ctxs: Vec<Arc<MediaContext>> = aud_slots
        .into_iter()
        .map(|(k, cached)| {
            cached
                .or_else(|| pool.local.get(&k).cloned())
                .expect("encoded audio asset missing from request pool")
        })
        .collect();
    let composed = compose_eg2_media_context(&img_ctxs, &aud_ctxs);
    if let Some(ref c) = composed {
        pool.retired.push(c.clone());
    }
    Ok(composed)
}

#[allow(clippy::too_many_arguments)]
async fn preprocess_and_encode_media_with_pool(
    state: &Arc<AppState>,
    images: Vec<Vec<u8>>,
    audios: Vec<DecodedAudio>,
    high_res: bool,
    max_patches: Option<usize>,
    exemplars_default_res: bool,
    pool: &mut RequestMediaPool,
    timings: &mut RequestTimings,
) -> Result<Option<Arc<MediaContext>>, Response> {
    if images.is_empty() && audios.is_empty() {
        return Ok(None);
    }
    let patch_size = state.engine.vision_patch_size();
    let patch_cap = state.engine.resolve_max_patches(high_res, max_patches);
    let exemplar_cap = state.engine.resolve_max_patches(false, None);

    if state.engine.is_eg2() {
        return preprocess_and_encode_media_eg2_pool(
            state,
            images,
            audios,
            patch_size,
            patch_cap,
            exemplar_cap,
            exemplars_default_res,
            pool,
            timings,
        )
        .await;
    }

    let persistent_lru = !pool.no_store && state.engine.media_cache.is_enabled();
    let effective_cap = if exemplars_default_res && images.len() > 1 {
        patch_cap.saturating_add(exemplar_cap.saturating_mul(images.len() - 1))
    } else {
        patch_cap
    };
    let req_key = raw_media_job_key(&images, &audios, patch_size, effective_cap);
    if let Some(hit) = pool.local.get(&req_key) {
        return Ok(Some(hit.clone()));
    }
    if persistent_lru {
        if let Some(hit) = state.engine.media_cache.get(&req_key) {
            pool.local.insert(req_key, hit.clone());
            return Ok(Some(hit));
        }
    }
    let cache_key = persistent_lru.then_some(req_key);

    let t_pre = Instant::now();
    let engine_pre = state.engine.clone();
    let pre_res = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let mut pre_imgs = Vec::with_capacity(images.len());
        for (idx, bytes) in images.iter().enumerate() {
            let cap = if exemplars_default_res && idx > 0 {
                exemplar_cap
            } else {
                patch_cap
            };
            pre_imgs.push(engine_pre.preprocess_raw_image(bytes, cap)?);
        }
        let mut pre_auds = Vec::with_capacity(audios.len());
        for clip in &audios {
            pre_auds.push(engine_pre.preprocess_raw_audio(&clip.samples_16k)?);
        }
        Ok((pre_imgs, pre_auds))
    })
    .await
    .map_err(|e| {
        json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({ "detail": format!("Media preprocessing join error: {e}") }),
        )
    })?;
    timings.media_pre_ms += t_pre.elapsed().as_secs_f64() * 1000.0;

    let (pre_imgs, pre_auds) = match pre_res {
        Ok(v) => v,
        Err(e) => return Err(bad_request(format!("Invalid media payload: {e}"))),
    };

    let t_enc = Instant::now();
    let ctx_opt = state
        .batcher
        .encode_media_cached(pre_imgs, pre_auds, cache_key)
        .await
        .map_err(|e| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({ "detail": format!("Media encoding error: {e}") }),
            )
        })?;
    timings.media_enc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;
    if let Some(ref ctx) = ctx_opt {
        pool.local.insert(req_key, ctx.clone());
    }
    Ok(ctx_opt)
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(serde_json::json!({
        "status": "ok",
        "device": state.device_label,
        "backend": "rust-candle",
        "model": state.engine.catalog.model_name,
        "capabilities": state.engine.capabilities,
        "cuda_graph": state.accel.cuda_graph,
        "native_fp8": state.accel.native_fp8,
        "prefix_kv": state.accel.prefix_kv,
        "prefix_kv_supported": state.engine.supports_prefix_kv(),
    }))
}

async fn v1_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_bearer_auth(&headers, &state.api_keys) {
        return unauthorized();
    }
    Json(serde_json::json!({
        "models": state.engine.catalog.entries,
    }))
    .into_response()
}

async fn parse_json_or_multipart(
    state: &Arc<AppState>,
    req: Request,
    strict: bool,
) -> Result<(HeaderMap, Value, HashMap<String, Vec<u8>>), Response> {
    let headers = req.headers().clone();
    if !check_bearer_auth(&headers, &state.api_keys) {
        return Err(unauthorized());
    }

    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if content_type.starts_with("multipart/form-data") {
        if !state.engine.capabilities.vision && !state.engine.capabilities.audio {
            return Err(bad_request(
                "Image assets and multipart/form-data requests require a vision-language model and are not supported by this text-only model.",
            ));
        }
        let mut mp = match Multipart::from_request(req, state).await {
            Ok(m) => m,
            Err(e) => {
                return Err(bad_request(format!(
                    "Invalid multipart/form-data body: {e}"
                )))
            }
        };
        let mut request_json_bytes: Option<Vec<u8>> = None;
        let mut files: HashMap<String, Vec<u8>> = HashMap::new();
        while let Some(field) = match mp.next_field().await {
            Ok(f) => f,
            Err(e) => {
                return Err(bad_request(format!(
                    "Failed reading multipart/form-data field: {e}"
                )))
            }
        } {
            let name = field.name().unwrap_or("").to_string();
            let bytes = match field.bytes().await {
                Ok(b) => b.to_vec(),
                Err(e) => {
                    return Err(bad_request(format!(
                        "Failed reading bytes for multipart field {name:?}: {e}"
                    )))
                }
            };
            if name == "request" {
                request_json_bytes = Some(bytes);
            } else if !name.is_empty() {
                files.insert(name, bytes);
            }
        }
        let Some(req_bytes) = request_json_bytes else {
            return Err(bad_request(
                "Multipart request must include a 'request' JSON field.",
            ));
        };
        let parsed: Value = match serde_json::from_slice(&req_bytes) {
            Ok(v) => v,
            Err(e) => {
                return Err(validation_error(vec![ValidationErrorItem {
                    loc: loc_strs(&["body", "request"]),
                    msg: format!("JSON decode error: {e}"),
                    err_type: "json_invalid".into(),
                }]))
            }
        };
        return Ok((headers, parsed, files));
    }

    let body = match Bytes::from_request(req, state).await {
        Ok(b) => b,
        Err(e) => {
            return Err(bad_request(format!("Failed reading request body: {e}")));
        }
    };
    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            if strict {
                return Err(validation_error(vec![ValidationErrorItem {
                    loc: loc_strs(&["body"]),
                    msg: format!("JSON decode error: {e}"),
                    err_type: "json_invalid".into(),
                }]));
            } else {
                return Err(bad_request(format!("Invalid JSON payload: {e}")));
            }
        }
    };
    Ok((headers, parsed, HashMap::new()))
}

struct PrefixKvBatchPlan {
    prefix_ids: Vec<u32>,
    adapter: Option<String>,
    staged: Vec<(String, PreparedQuestionMeta, Vec<SequencePass>)>,
    use_adaptive_orders: bool,
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn prepare_parsed_question_passes(
    engine: &HerbEngine,
    q: &ParsedQuestion,
    raw_state_ids: &[u32],
    cleaned_state: &Value,
    orders: usize,
    seq_limit: usize,
    on_overflow: OverflowPolicy,
    media_ctx: Option<Arc<MediaContext>>,
    norm_q: &dyn Fn(&Value) -> Value,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>), String> {
    let use_eg2_path =
        engine.is_pure_eg2() || (engine.is_dual_tower() && media_ctx.is_some());
    if use_eg2_path {
        let eg2 = engine.eg2.as_ref().expect("eg2 runtime required");
        let res = match q {
            ParsedQuestion::Noul {
                instructions,
                criteria_true,
                criteria_false,
            } => {
                let ci = instructions.as_ref().map(norm_q);
                let ct = criteria_true.as_ref().map(norm_q);
                let cf = criteria_false.as_ref().map(norm_q);
                eg2.prepare_noul_passes(
                    cleaned_state,
                    ci.as_ref(),
                    ct.as_ref(),
                    cf.as_ref(),
                    seq_limit,
                    on_overflow,
                    media_ctx,
                )
            }
            ParsedQuestion::Choice {
                instructions,
                criteria,
            } => {
                let ci = instructions.as_ref().map(norm_q);
                let cleaned_crit: IndexMap<String, Option<Value>> = criteria
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_ref().map(norm_q)))
                    .collect();
                eg2.prepare_choice_passes(
                    cleaned_state,
                    ci.as_ref(),
                    &cleaned_crit,
                    orders,
                    seq_limit,
                    on_overflow,
                    media_ctx,
                )
            }
            ParsedQuestion::Score {
                instructions,
                criteria,
            } => {
                let ci = instructions.as_ref().map(norm_q);
                let cleaned_crit: Vec<Value> = criteria.iter().map(norm_q).collect();
                eg2.prepare_score_passes(
                    cleaned_state,
                    ci.as_ref(),
                    &cleaned_crit,
                    seq_limit,
                    on_overflow,
                    media_ctx,
                )
            }
            ParsedQuestion::Box { .. } | ParsedQuestion::Span { .. } => unreachable!(),
        };
        return res.map_err(|e| e.to_string());
    }
    let tok_attn = engine.vision_fusion_tok_attn;
    let prep = match q {
        ParsedQuestion::Noul {
            instructions,
            criteria_true,
            criteria_false,
        } => {
            let ci = instructions.as_ref().map(norm_q);
            let ct = criteria_true.as_ref().map(norm_q);
            let cf = criteria_false.as_ref().map(norm_q);
            prepare_noul_passes_with_media(
                &engine.tokenizer,
                raw_state_ids,
                ci.as_ref(),
                ct.as_ref(),
                cf.as_ref(),
                seq_limit,
                on_overflow,
                media_ctx,
                tok_attn,
            )
        }
        ParsedQuestion::Choice {
            instructions,
            criteria,
        } => {
            let ci = instructions.as_ref().map(norm_q);
            let cleaned_crit: IndexMap<String, Option<Value>> = criteria
                .iter()
                .map(|(k, v)| (k.clone(), v.as_ref().map(norm_q)))
                .collect();
            prepare_choice_passes_with_media(
                &engine.tokenizer,
                raw_state_ids,
                ci.as_ref(),
                &cleaned_crit,
                orders,
                seq_limit,
                on_overflow,
                media_ctx,
                tok_attn,
            )
        }
        ParsedQuestion::Score {
            instructions,
            criteria,
        } => {
            let ci = instructions.as_ref().map(norm_q);
            let cleaned_crit: Vec<Value> = criteria.iter().map(norm_q).collect();
            prepare_score_passes_with_media(
                &engine.tokenizer,
                raw_state_ids,
                ci.as_ref(),
                &cleaned_crit,
                seq_limit,
                on_overflow,
                media_ctx,
                tok_attn,
            )
        }
        ParsedQuestion::Box { .. } | ParsedQuestion::Span { .. } => unreachable!(),
    };
    prep.map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn try_prepare_prefix_kv_batch(
    engine: &HerbEngine,
    prefix_kv_enabled: bool,
    raw_state_ids: &[u32],
    grouped: &IndexMap<(Vec<String>, Vec<String>), Vec<String>>,
    has_extra_media: bool,
    validated: &ValidatedSystemOne,
    other_qids: &[String],
    orders: usize,
    seq_limit: usize,
    on_overflow: OverflowPolicy,
    orders_margin: f32,
    orders_inline_max_tokens: usize,
    norm_q: &dyn Fn(&Value) -> Value,
) -> Result<Option<PrefixKvBatchPlan>, String> {
    if !prefix_kv_enabled
        || other_qids.is_empty()
        || raw_state_ids.is_empty()
        || has_extra_media
        || seq_limit > engine.max_pos()
        || grouped.len() != 1
    {
        return Ok(None);
    }
    let Some(((eff_img_keys, eff_aud_keys), group_qids)) = grouped.iter().next() else {
        return Ok(None);
    };
    if !eff_img_keys.is_empty() || !eff_aud_keys.is_empty() {
        return Ok(None);
    }

    // Require one uniform effective adapter across all non-box questions so a single
    // StatePrefixKv serves every pass safely.
    let resolve_adapter = |qid: &str| -> Option<String> {
        validated
            .question_adapters
            .get(qid)
            .and_then(|a| a.as_ref())
            .or(validated.adapter.as_ref())
            .cloned()
    };
    let common_adapter = resolve_adapter(&group_qids[0]);
    if group_qids[1..]
        .iter()
        .any(|qid| resolve_adapter(qid) != common_adapter)
    {
        return Ok(None);
    }

    let bos_id = engine.tokenizer.bos_id;
    let bos_len = usize::from(bos_id.is_some());
    let mut staged: Vec<(String, PreparedQuestionMeta, Vec<SequencePass>)> =
        Vec::with_capacity(group_qids.len());
    let mut max_suffix_len = 0usize;

    for qid in group_qids {
        let q = &validated.questions[qid];
        let (meta, mut q_passes) = prepare_parsed_question_passes(
            engine,
            q,
            &[],
            &Value::Null,
            orders,
            seq_limit,
            on_overflow,
            None,
            norm_q,
        )?;
        for p in &mut q_passes {
            p.strip_bos_for_prefix_suffix(bos_id);
            if common_adapter.is_some() {
                p.adapter = common_adapter.clone();
            }
            max_suffix_len = max_suffix_len.max(p.unpadded_len);
        }
        staged.push((qid.clone(), meta, q_passes));
    }

    if bos_len + max_suffix_len > seq_limit {
        return Err(format!(
            "Question/options ({}) exceed max_seq_len={seq_limit}.",
            bos_len + max_suffix_len
        ));
    }
    let shared_room = seq_limit - bos_len - max_suffix_len;
    if shared_room == 0 {
        return Ok(None);
    }

    let n_state = raw_state_ids.len();
    let truncated = n_state > shared_room;
    let dropped_state_tokens = n_state.saturating_sub(shared_room);
    if truncated && on_overflow == OverflowPolicy::Error {
        return Err(format!(
            "Input ({} tokens) exceeds max_seq_len={seq_limit} with on_overflow='error' (exceeds maximum context length).",
            bos_len + n_state + max_suffix_len
        ));
    }

    let state_cap = n_state.min(shared_room);
    let mut prefix_ids = Vec::with_capacity(bos_len + state_cap);
    if let Some(bos) = bos_id {
        prefix_ids.push(bos);
    }
    prefix_ids.extend_from_slice(&raw_state_ids[..state_cap]);

    let cache_enabled = engine.prefix_kv_cache_enabled();
    let cache_hit = engine.has_cached_prefix_kv(&prefix_ids, common_adapter.as_deref());
    let total_suffix_passes: usize = staged.iter().map(|(_, _, ps)| ps.len()).sum();
    if !cache_hit && !cache_enabled && total_suffix_passes < 2 {
        return Ok(None);
    }

    let prefix_len = prefix_ids.len();
    let mut total_staged_tokens = 0usize;
    for (_, meta, q_passes) in &mut staged {
        let q_max_suffix = q_passes.iter().map(|p| p.unpadded_len).max().unwrap_or(0);
        meta.apply_prefix_metrics(prefix_len, q_max_suffix, truncated, dropped_state_tokens);
        for p in q_passes.iter() {
            total_staged_tokens = total_staged_tokens.saturating_add(prefix_len + p.unpadded_len);
        }
    }

    // Only defer Choice tail permutations when StatePrefixKv caching can serve pass-2;
    // otherwise running all orders together shares the single prefix encode.
    let use_adaptive_orders = (cache_enabled || cache_hit)
        && should_defer_adaptive_orders(
            orders,
            orders_margin,
            orders_inline_max_tokens,
            total_staged_tokens,
        );

    Ok(Some(PrefixKvBatchPlan {
        prefix_ids,
        adapter: common_adapter,
        staged,
        use_adaptive_orders,
    }))
}

#[derive(Default)]
struct PassTraceStats {
    passes_submitted: usize,
    encoder_batch_calls: usize,
    batch_ids: Vec<u64>,
    prefix_kv: bool,
}

async fn run_other_passes(
    state: &AppState,
    prefix_ctx: Option<(&[u32], Option<&str>)>,
    passes: Vec<SequencePass>,
    calibrate: bool,
    timings: &mut RequestTimings,
    pass_trace: &mut PassTraceStats,
) -> Result<Vec<Vec<f32>>, Response> {
    let passes_count = passes.len();
    let t_inf = Instant::now();
    let res = match prefix_ctx {
        Some((prefix_ids, adapter)) => {
            pass_trace.prefix_kv = true;
            state
                .batcher
                .submit_with_prefix_timed(
                    prefix_ids.to_vec(),
                    adapter.map(str::to_owned),
                    passes,
                    calibrate,
                )
                .await
                .map(|(logits, gpu_ms)| (logits, gpu_ms, Vec::new()))
        }
        None => state.batcher.submit_many_traced(passes, calibrate).await,
    };
    let (logits, gpu_ms, batch_ids) = match res {
        Ok(l) => l,
        Err(e) => {
            return Err(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({ "detail": format!("Inference error: {e}") }),
            ));
        }
    };
    let wall_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
    timings.infer_ms += gpu_ms;
    timings.queue_ms += (wall_ms - gpu_ms).max(0.0);
    pass_trace.passes_submitted += passes_count;
    for batch_id in batch_ids {
        if !pass_trace.batch_ids.contains(&batch_id) {
            pass_trace.batch_ids.push(batch_id);
            pass_trace.encoder_batch_calls += 1;
        }
    }
    Ok(logits)
}

async fn handle_keyed_eval_parsed(
    state: Arc<AppState>,
    headers: HeaderMap,
    parsed_json: Value,
    multipart_files: HashMap<String, Vec<u8>>,
    strict: bool,
    req_start: Instant,
    mut timings: RequestTimings,
) -> Response {
    // Validate TypeSafe danger-zone headers on /v1/systemone
    let mut long_context = false;
    if strict {
        if let Some(hdr) = headers.get("typesafe-danger-zone-images") {
            if hdr.to_str().ok() != Some("true") {
                return validation_error(vec![ValidationErrorItem {
                    loc: loc_strs(&["header", "TypeSafe-Danger-Zone-Images"]),
                    msg: "Input should be 'true'".into(),
                    err_type: "literal_error".into(),
                }]);
            }
        }
        if let Some(hdr) = headers.get("typesafe-danger-zone-audio") {
            if hdr.to_str().ok() != Some("true") {
                return validation_error(vec![ValidationErrorItem {
                    loc: loc_strs(&["header", "TypeSafe-Danger-Zone-Audio"]),
                    msg: "Input should be 'true'".into(),
                    err_type: "literal_error".into(),
                }]);
            }
        }
        if let Some(hdr) = headers.get("typesafe-danger-zone-long-context") {
            if hdr.to_str().ok() != Some("true") {
                return validation_error(vec![ValidationErrorItem {
                    loc: loc_strs(&["header", "TypeSafe-Danger-Zone-Long-Context"]),
                    msg: "Input should be 'true'".into(),
                    err_type: "literal_error".into(),
                }]);
            }
            long_context = true;
        }
    }

    let validated = match validate_systemone_request(&parsed_json, strict) {
        Ok(v) => v,
        Err(errs) => return validation_error(errs),
    };

    if strict {
        let model_str = validated.model.as_deref().unwrap_or("");
        if !state.engine.catalog.is_accepted(model_str) {
            return bad_request(format!(
                "Unknown model {model_str:?}. Available models: {:?}",
                state.engine.catalog.sorted_names()
            ));
        }
    }

    let validate_adapter_name = |name: &str| -> Result<(), Response> {
        if !state.engine.text_adapters.contains(name) {
            let mut available: Vec<&str> = state
                .engine
                .text_adapters
                .iter()
                .map(String::as_str)
                .collect();
            available.sort_unstable();
            return Err(bad_request(format!(
                "Requested adapter {name:?} is not loaded. Available adapters: {available:?}"
            )));
        }
        Ok(())
    };
    if let Some(name) = validated.adapter.as_deref() {
        if let Err(resp) = validate_adapter_name(name) {
            return resp;
        }
    }
    for q_adapter in validated.question_adapters.values().flatten() {
        if let Err(resp) = validate_adapter_name(q_adapter) {
            return resp;
        }
    }

    let caps = state.engine.capabilities;
    let payload_obj = parsed_json.as_object().unwrap();
    let no_store = request_disallows_cache(&headers, Some(&parsed_json));
    let mut req_media_pool = RequestMediaPool::new(no_store, state.batcher.clone());
    let t_dec = Instant::now();
    let extracted: ExtractedAssets =
        match extract_assets_from_payload(payload_obj, caps, &multipart_files) {
            Ok(a) => a,
            Err(e) => return bad_request(e.to_string()),
        };
    timings.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;

    let mut box_qids: Vec<String> = Vec::new();
    let mut span_qids: Vec<String> = Vec::new();
    let mut other_qids: Vec<String> = Vec::new();
    for (qid, q) in &validated.questions {
        if matches!(q, ParsedQuestion::Box { .. }) {
            if !caps.box_head {
                return bad_request(
                    "Box questions require a vision-language model and are not supported by this text-only model.",
                );
            }
            box_qids.push(qid.clone());
        } else if matches!(q, ParsedQuestion::Span { .. }) {
            if !caps.span {
                return bad_request(format!(
                    "Model '{}' does not support 'span' questions.",
                    state.engine.catalog.model_name
                ));
            }
            span_qids.push(qid.clone());
        } else {
            other_qids.push(qid.clone());
        }
    }

    if !box_qids.is_empty() && !extracted.has_any_images() {
        return bad_request("Box questions require at least one image asset.");
    }

    let seq_limit = if long_context {
        state.long_context_max_seq_len.unwrap_or(state.max_seq_len)
    } else {
        state.standard_max_seq_len.unwrap_or(state.max_seq_len)
    };
    let orders = validated
        .orders_override
        .unwrap_or(state.default_orders)
        .clamp(1, 4);
    let calibrate = validated.calibrate_override.unwrap_or(true);
    let high_res = validated.high_res_override.unwrap_or(false);
    let max_patches = validated.max_patches_override;

    // Asset placeholder routing & cleanup (exact parity with deploy/hf_endpoint/handler.py)
    let img_keys: Vec<String> = extracted.named_images.keys().cloned().collect();
    let aud_keys: Vec<String> = extracted.named_audios.keys().cloned().collect();

    let state_img_keys = find_referenced_asset_keys(&validated.state, &img_keys);
    let state_aud_keys = find_referenced_asset_keys(&validated.state, &aud_keys);
    let state_path_to_img_keys = map_state_paths_to_asset_keys(&validated.state, &img_keys);
    let mut leaf_to_img_paths: HashMap<String, Vec<String>> = HashMap::new();
    for path in state_path_to_img_keys.keys() {
        let leaf = path.rsplit('.').next().unwrap_or(path).to_string();
        leaf_to_img_paths.entry(leaf).or_default().push(path.clone());
    }
    let state_path_to_aud_keys = map_state_paths_to_asset_keys(&validated.state, &aud_keys);
    let mut leaf_to_aud_paths: HashMap<String, Vec<String>> = HashMap::new();
    for path in state_path_to_aud_keys.keys() {
        let leaf = path.rsplit('.').next().unwrap_or(path).to_string();
        leaf_to_aud_paths.entry(leaf).or_default().push(path.clone());
    }

    let mut q_ref_imgs: HashMap<String, Vec<String>> = HashMap::new();
    let mut q_ref_auds: HashMap<String, Vec<String>> = HashMap::new();
    let mut any_ref_imgs: HashSet<String> = state_img_keys.iter().cloned().collect();
    let mut any_ref_auds: HashSet<String> = state_aud_keys.iter().cloned().collect();
    for (qid, raw_q) in &validated.raw_questions {
        let ri = find_referenced_asset_keys(raw_q, &img_keys);
        let ra = find_referenced_asset_keys(raw_q, &aud_keys);
        for k in &ri {
            any_ref_imgs.insert(k.clone());
        }
        for k in &ra {
            any_ref_auds.insert(k.clone());
        }
        q_ref_imgs.insert(qid.clone(), ri);
        q_ref_auds.insert(qid.clone(), ra);
    }

    let mut shared_img_keys = state_img_keys.clone();
    for k in &img_keys {
        if !any_ref_imgs.contains(k) {
            shared_img_keys.push(k.clone());
        }
    }
    let mut shared_aud_keys = state_aud_keys.clone();
    for k in &aud_keys {
        if !any_ref_auds.contains(k) {
            shared_aud_keys.push(k.clone());
        }
    }

    let mut replacements: HashMap<String, String> = HashMap::new();
    for (idx, k) in img_keys.iter().enumerate() {
        let rep = if img_keys.len() == 1 {
            "[image]".to_string()
        } else {
            format!("[image {}]", idx + 1)
        };
        replacements.insert(k.clone(), rep);
    }
    for (idx, k) in aud_keys.iter().enumerate() {
        let rep = if aud_keys.len() == 1 {
            "[audio]".to_string()
        } else {
            format!("[audio {}]", idx + 1)
        };
        replacements.insert(k.clone(), rep);
    }

    let cleaned_state = replace_asset_placeholders(&validated.state, &replacements);
    let raw_state_ids = if state.engine.is_pure_eg2() {
        Vec::new()
    } else {
        match encode_state_async(&state.engine, &cleaned_state, true).await {
            Ok(ids) => ids,
            Err(e) => return bad_request(e.to_string()),
        }
    };

    let mut answers_by_qid: HashMap<String, Value> = HashMap::new();
    let mut total_input_tokens: usize = 0;
    let mut any_truncated = false;
    let mut max_dropped_state_tokens: usize = 0;

    let norm_q = |v: &Value| -> Value {
        normalize_question_media_refs(
            v,
            &img_keys,
            &aud_keys,
            &state_path_to_img_keys,
            &leaf_to_img_paths,
            &state_path_to_aud_keys,
            &leaf_to_aud_paths,
        )
    };

    // 1. Non-box questions grouped by effective (img_keys, aud_keys) so media encodes ONCE per group
    let mut pass_trace = PassTraceStats::default();
    if !other_qids.is_empty() {
        let mut grouped: IndexMap<(Vec<String>, Vec<String>), Vec<String>> = IndexMap::new();
        for qid in &other_qids {
            let mut eff_imgs = Vec::new();
            let mut seen_i = HashSet::new();
            for k in shared_img_keys
                .iter()
                .chain(q_ref_imgs.get(qid).into_iter().flatten())
            {
                if seen_i.insert(k.clone()) {
                    eff_imgs.push(k.clone());
                }
            }
            let mut eff_auds = Vec::new();
            let mut seen_a = HashSet::new();
            for k in shared_aud_keys
                .iter()
                .chain(q_ref_auds.get(qid).into_iter().flatten())
            {
                if seen_a.insert(k.clone()) {
                    eff_auds.push(k.clone());
                }
            }
            grouped
                .entry((eff_imgs, eff_auds))
                .or_default()
                .push(qid.clone());
        }

        let prefix_plan = match try_prepare_prefix_kv_batch(
            &state.engine,
            state.accel.prefix_kv && state.engine.supports_prefix_kv(),
            &raw_state_ids,
            &grouped,
            !extracted.extra_images.is_empty() || !extracted.extra_audios.is_empty(),
            &validated,
            &other_qids,
            orders,
            seq_limit,
            state.on_overflow,
            state.orders_margin,
            state.orders_inline_max_tokens,
            &norm_q,
        ) {
            Ok(plan) => plan,
            Err(msg) => return bad_request(msg),
        };

        let (staged, adaptive_orders, prefix_ctx) = if let Some(plan) = prefix_plan {
            (
                plan.staged,
                plan.use_adaptive_orders,
                Some((plan.prefix_ids, plan.adapter)),
            )
        } else {
            let mut staged: Vec<(String, PreparedQuestionMeta, Vec<SequencePass>)> =
                Vec::with_capacity(other_qids.len());
            let mut total_staged_tokens: usize = 0;

            for ((eff_img_keys, eff_aud_keys), group_qids) in grouped {
                let mut group_imgs: Vec<Vec<u8>> = eff_img_keys
                    .iter()
                    .filter_map(|k| extracted.named_images.get(k).cloned())
                    .collect();
                group_imgs.extend(extracted.extra_images.iter().cloned());

                let mut group_auds: Vec<DecodedAudio> = eff_aud_keys
                    .iter()
                    .filter_map(|k| extracted.named_audios.get(k).cloned())
                    .collect();
                group_auds.extend(extracted.extra_audios.iter().cloned());

                let media_ctx = match preprocess_and_encode_media_with_pool(
                    &state,
                    group_imgs,
                    group_auds,
                    high_res,
                    max_patches,
                    false,
                    &mut req_media_pool,
                    &mut timings,
                )
                .await
                {
                    Ok(m) => m,
                    Err(resp) => return resp,
                };

                for qid in group_qids {
                    let q = &validated.questions[&qid];
                    let (meta, mut q_passes) = match prepare_parsed_question_passes(
                        &state.engine,
                        q,
                        &raw_state_ids,
                        &cleaned_state,
                        orders,
                        seq_limit,
                        state.on_overflow,
                        media_ctx.clone(),
                        &norm_q,
                    ) {
                        Ok(p) => p,
                        Err(msg) => return bad_request(msg),
                    };
                    let eff_adapter = validated
                        .question_adapters
                        .get(&qid)
                        .and_then(|a| a.as_ref())
                        .or(validated.adapter.as_ref())
                        .cloned();
                    if eff_adapter.is_some() {
                        for p in &mut q_passes {
                            p.adapter = eff_adapter.clone();
                        }
                    }
                    for p in &q_passes {
                        total_staged_tokens = total_staged_tokens.saturating_add(p.total_len());
                    }
                    staged.push((qid, meta, q_passes));
                }
            }

            let adaptive_orders = should_defer_adaptive_orders(
                orders,
                state.orders_margin,
                state.orders_inline_max_tokens,
                total_staged_tokens,
            );
            (staged, adaptive_orders, None)
        };
        let mut all_passes: Vec<SequencePass> = Vec::new();
        let mut prepared: Vec<(String, PreparedQuestionMeta, usize, usize, Vec<SequencePass>)> =
            Vec::with_capacity(staged.len());
        for (qid, meta, mut q_passes) in staged {
            let start = all_passes.len();
            let deferred = if adaptive_orders
                && matches!(meta, PreparedQuestionMeta::Choice { .. })
                && q_passes.len() >= 2
            {
                let tail = q_passes.split_off(1);
                all_passes.extend(q_passes);
                tail
            } else {
                all_passes.extend(q_passes);
                Vec::new()
            };
            prepared.push((qid, meta, start, all_passes.len(), deferred));
        }

        let prefix_ctx_ref = prefix_ctx
            .as_ref()
            .map(|(ids, ad)| (ids.as_slice(), ad.as_deref()));
        let all_logits = match run_other_passes(
            &state,
            prefix_ctx_ref,
            all_passes,
            calibrate,
            &mut timings,
            &mut pass_trace,
        )
        .await
        {
            Ok(l) => l,
            Err(resp) => return resp,
        };

        let mut extra_passes: Vec<SequencePass> = Vec::new();
        let mut extra_ranges: HashMap<usize, (usize, usize)> = HashMap::new();
        if adaptive_orders {
            for (idx, (_qid, _meta, start, end, deferred)) in prepared.iter_mut().enumerate() {
                if deferred.is_empty() || *end <= *start {
                    continue;
                }
                if let Some(margin) = logit_top2_margin(&all_logits[*start]) {
                    if margin < state.orders_margin {
                        let e_start = extra_passes.len();
                        extra_passes.append(deferred);
                        extra_ranges.insert(idx, (e_start, extra_passes.len()));
                    }
                }
            }
        }

        let extra_logits = if !extra_passes.is_empty() {
            match run_other_passes(
                &state,
                prefix_ctx_ref,
                extra_passes,
                calibrate,
                &mut timings,
                &mut pass_trace,
            )
            .await
            {
                Ok(l) => l,
                Err(resp) => return resp,
            }
        } else {
            Vec::new()
        };

        for (idx, (qid, meta, start, end, _deferred)) in prepared.into_iter().enumerate() {
            total_input_tokens += meta.input_tokens();
            any_truncated |= meta.is_truncated();
            max_dropped_state_tokens = max_dropped_state_tokens.max(meta.dropped_state_tokens());
            let combined_logits: Vec<Vec<f32>>;
            let slice_ref: &[Vec<f32>] = if let Some(&(es, ee)) = extra_ranges.get(&idx) {
                let mut merged = Vec::with_capacity((end - start) + (ee - es));
                merged.extend_from_slice(&all_logits[start..end]);
                merged.extend_from_slice(&extra_logits[es..ee]);
                combined_logits = merged;
                &combined_logits
            } else {
                &all_logits[start..end]
            };
            match format_systemone_answer(&meta, slice_ref, strict) {
                Ok(ans) => {
                    answers_by_qid.insert(qid, ans);
                }
                Err(e) => {
                    return json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({ "detail": format!("Formatting error: {e}") }),
                    );
                }
            }
        }
    }

    // 2. Box questions (default high_res=true unless caller passed high_res or max_patches)
    // Deduplicate image preprocessing & SigLIP2 encoding per target asset across all box questions
    // (and across requests via `MediaContextCache`), then run all box questions in a single
    // packed varlen FlashAttention-2 UltraBERT backbone pass via `submit_box_batch_with_media`.
    if !box_qids.is_empty() {
        let box_high_res = validated
            .high_res_override
            .unwrap_or(max_patches.is_none());
        let mut box_media_by_target: HashMap<String, Arc<MediaContext>> = HashMap::new();
        let mut box_instrs: Vec<Value> = Vec::with_capacity(box_qids.len());
        let mut box_medias: Vec<Arc<MediaContext>> = Vec::with_capacity(box_qids.len());
        let mut box_media_keys: Vec<Vec<String>> = Vec::with_capacity(box_qids.len());

        for qid in &box_qids {
            let raw_instr = match &validated.questions[qid] {
                ParsedQuestion::Box { instructions } => {
                    instructions.clone().unwrap_or_else(|| Value::String(String::new()))
                }
                _ => unreachable!(),
            };

            let (cache_slot, target_and_exemplar_bytes, keys_for_q): (String, Vec<Vec<u8>>, Vec<String>) =
                if !extracted.named_images.is_empty() {
                    let (chosen_key, exemplar_keys) = select_box_target_and_exemplars(
                        &raw_instr,
                        &img_keys,
                        &state_img_keys,
                        &shared_img_keys,
                        &state_path_to_img_keys,
                        &leaf_to_img_paths,
                    );
                    let mut imgs = Vec::with_capacity(1 + exemplar_keys.len());
                    let mut keys = Vec::with_capacity(1 + exemplar_keys.len());
                    imgs.push(extracted.named_images[&chosen_key].clone());
                    keys.push(chosen_key.clone());
                    let mut slot = chosen_key;
                    for ek in &exemplar_keys {
                        if let Some(eb) = extracted.named_images.get(ek) {
                            slot.push('|');
                            slot.push_str(ek);
                            imgs.push(eb.clone());
                            keys.push(ek.clone());
                        }
                    }
                    (slot, imgs, keys)
                } else {
                    (
                        format!("__extra_{}__", extracted.extra_images.len()),
                        extracted.extra_images.clone(),
                        Vec::new(),
                    )
                };

            let media_ctx = if let Some(cached) = box_media_by_target.get(&cache_slot) {
                cached.clone()
            } else {
                let encoded = match preprocess_and_encode_media_with_pool(
                    &state,
                    target_and_exemplar_bytes,
                    Vec::new(),
                    box_high_res,
                    max_patches,
                    true,
                    &mut req_media_pool,
                    &mut timings,
                )
                .await
                {
                    Ok(Some(m)) => m,
                    Ok(None) => return bad_request("Box questions require at least one image asset."),
                    Err(resp) => return resp,
                };
                box_media_by_target.insert(cache_slot, encoded.clone());
                encoded
            };

            box_instrs.push(norm_q(&raw_instr));
            box_medias.push(media_ctx);
            box_media_keys.push(keys_for_q);
        }

        let t_binf = Instant::now();
        let (preds, gpu_ms) = match state
            .batcher
            .submit_box_batch_with_media(
                cleaned_state.clone(),
                box_instrs,
                box_medias,
                Some(box_media_keys),
                true,
            )
            .await
        {
            Ok(p) => p,
            Err(e) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    serde_json::json!({ "detail": format!("Box inference error: {e}") }),
                )
            }
        };
        let wall_ms = t_binf.elapsed().as_secs_f64() * 1000.0;
        timings.infer_ms += gpu_ms;
        timings.queue_ms += (wall_ms - gpu_ms).max(0.0);
        for (qid, pred) in box_qids.into_iter().zip(preds.into_iter()) {
            total_input_tokens += pred.input_tokens;
            answers_by_qid.insert(qid, format_box_answer(&pred, strict));
        }
    }

    // 3. Span questions (full-bidirectional gated-LoRA extraction over raw unescaped target_text)
    for qid in span_qids {
        let ParsedQuestion::Span {
            mode,
            target,
            instructions,
            labels,
            threshold,
            max_spans,
            allow_overlap,
        } = &validated.questions[&qid]
        else {
            unreachable!();
        };
        let Some((resolved_target, target_text)) =
            resolve_span_target_text(&validated.state, target.as_deref())
        else {
            return validation_error(vec![ValidationErrorItem {
                loc: vec![
                    Value::String("body".into()),
                    Value::String("questions".into()),
                    Value::String(qid),
                    Value::String("target".into()),
                ],
                msg: "Span 'target' must resolve to a string value".into(),
                err_type: "value_error".into(),
            }]);
        };
        let span_context = build_span_context(
            mode.as_str(),
            instructions.as_str(),
            &validated.state,
            resolved_target.as_str(),
        );
        let span_req = SpanRequest {
            mode: mode.clone(),
            target: resolved_target,
            target_text,
            context: span_context,
            instructions: instructions.clone(),
            labels: labels.clone(),
            threshold: *threshold,
            max_spans: *max_spans,
            allow_overlap: *allow_overlap,
        };
        let t_sinf = Instant::now();
        let (ans, in_toks, gpu_ms) = match state.batcher.submit_span(span_req).await {
            Ok(res) => res,
            Err(e) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    serde_json::json!({ "detail": format!("Span inference error: {e}") }),
                );
            }
        };
        let wall_ms = t_sinf.elapsed().as_secs_f64() * 1000.0;
        timings.infer_ms += gpu_ms;
        timings.queue_ms += (wall_ms - gpu_ms).max(0.0);
        total_input_tokens += in_toks;
        answers_by_qid.insert(qid, serde_json::to_value(&ans).unwrap_or(Value::Null));
    }

    let mut answers_map = Map::new();
    for qid in validated.questions.keys() {
        if let Some(ans) = answers_by_qid.remove(qid) {
            answers_map.insert(qid.clone(), ans);
        }
    }

    let num_answers = answers_map.len();
    let mut resp = Json(serde_json::json!({
        "model": state.engine.catalog.model_name,
        "answers": Value::Object(answers_map),
        "usage": {
            "input_tokens": total_input_tokens,
        }
    }))
    .into_response();
    if let Ok(hv) = HeaderValue::from_str(if any_truncated { "true" } else { "false" }) {
        resp.headers_mut()
            .insert(header::HeaderName::from_static("x-herb-truncated"), hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&seq_limit.to_string()) {
        resp.headers_mut()
            .insert(header::HeaderName::from_static("x-herb-max-seq-len"), hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&max_dropped_state_tokens.to_string()) {
        resp.headers_mut().insert(
            header::HeaderName::from_static("x-herb-dropped-state-tokens"),
            hv,
        );
    }
    tracing::debug!(
        target: "herb_serve::pass_trace",
        endpoint = if strict { "/v1/systemone" } else { "/v1/predict" },
        model = %state.engine.catalog.model_name,
        questions = num_answers,
        passes_submitted = pass_trace.passes_submitted,
        encoder_batch_calls = pass_trace.encoder_batch_calls,
        batch_ids = ?pass_trace.batch_ids,
        prefix_kv = pass_trace.prefix_kv,
        input_tokens = total_input_tokens,
        parse_ms = timings.parse_ms,
        queue_ms = timings.queue_ms,
        infer_ms = timings.infer_ms,
        total_ms = req_start.elapsed().as_secs_f64() * 1000.0,
        "keyed_eval_completed"
    );
    attach_server_timing(resp, req_start, &timings)
}

async fn v1_systemone(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let req_start = Instant::now();
    let (headers, parsed_json, files) = match parse_json_or_multipart(&state, req, true).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let timings = RequestTimings {
        parse_ms: req_start.elapsed().as_secs_f64() * 1000.0,
        ..Default::default()
    };
    handle_keyed_eval_parsed(state, headers, parsed_json, files, true, req_start, timings).await
}

async fn v1_predict(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let req_start = Instant::now();
    let (headers, parsed_json, files) = match parse_json_or_multipart(&state, req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let timings = RequestTimings {
        parse_ms: req_start.elapsed().as_secs_f64() * 1000.0,
        ..Default::default()
    };
    handle_keyed_eval_parsed(state, headers, parsed_json, files, false, req_start, timings).await
}

fn normalize_legacy_kind(raw: Option<&str>) -> Option<String> {
    raw.map(|s| {
        let norm = s.trim().to_ascii_lowercase();
        if norm == "verify" {
            "noul".to_string()
        } else {
            norm
        }
    })
}

fn merge_hf_envelope(data: &Map<String, Value>) -> (Map<String, Value>, Option<Value>) {
    let raw_inputs = data.get("inputs").cloned();
    let raw_params = data.get("parameters").and_then(|v| v.as_object());

    if let Some(Value::Array(_)) = &raw_inputs {
        let params = raw_params.cloned().unwrap_or_default();
        return (params, raw_inputs);
    }

    let mut payload = Map::new();
    for (k, v) in data {
        if k != "inputs" && k != "parameters" {
            payload.insert(k.clone(), v.clone());
        }
    }

    if let Some(Value::Object(inp_map)) = &raw_inputs {
        for (k, v) in inp_map {
            payload.entry(k.clone()).or_insert_with(|| v.clone());
        }
    } else if let Some(ref inp) = raw_inputs {
        if !inp.is_null() && !payload.contains_key("state") {
            payload.insert("state".to_string(), inp.clone());
        }
    }

    if let Some(params) = raw_params {
        for (k, v) in params {
            payload.insert(k.clone(), v.clone());
        }
    }

    (payload, raw_inputs)
}

fn options_value_to_map(val: &Value) -> Result<IndexMap<String, Option<Value>>, String> {
    match val {
        Value::Object(map) => {
            let mut out = IndexMap::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), if v.is_null() { None } else { Some(v.clone()) });
            }
            Ok(out)
        }
        Value::Array(arr) => {
            let mut out = IndexMap::with_capacity(arr.len());
            for item in arr {
                let s = match item {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                out.insert(s.clone(), Some(Value::String(s)));
            }
            Ok(out)
        }
        _ => Err("`options`/`criteria` must be an object or array.".to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn prepare_legacy_item(
    state: &AppState,
    raw_state_ids: &[u32],
    state_val: &Value,
    spec: &Value,
    default_kind: Option<&str>,
    default_orders: usize,
    default_max_seq_len: usize,
    default_overflow: OverflowPolicy,
    media: Option<Arc<MediaContext>>,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>), String> {
    let use_eg2_path =
        state.engine.is_pure_eg2() || (state.engine.is_dual_tower() && media.is_some());
    if use_eg2_path {
        let eg2 = state.engine.eg2.as_ref().expect("eg2 runtime required");
        if let Value::String(s) = spec {
            return eg2
                .prepare_noul_passes(
                    state_val,
                    Some(&Value::String(s.clone())),
                    None,
                    None,
                    default_max_seq_len,
                    default_overflow,
                    media,
                )
                .map_err(|e| e.to_string());
        }
        let Some(obj) = spec.as_object() else {
            return Err("Question specification must be a string or object.".to_string());
        };
        let q_val = obj.get("question").or_else(|| obj.get("instructions"));
        let options = obj.get("options").or_else(|| obj.get("criteria"));
        let levels = obj.get("levels");
        let raw_kind = obj
            .get("kind")
            .or_else(|| obj.get("type"))
            .and_then(|v| v.as_str())
            .or(default_kind);
        let kind = normalize_legacy_kind(raw_kind).unwrap_or_else(|| {
            if levels.is_some() {
                "score".to_string()
            } else if options.is_some() {
                "choice".to_string()
            } else {
                "noul".to_string()
            }
        });
        let orders = obj
            .get("orders")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(default_orders)
            .clamp(1, 4);
        let max_seq_len = obj
            .get("max_seq_len")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(default_max_seq_len);
        let overflow = match obj.get("on_overflow").and_then(|v| v.as_str()) {
            Some(s) => OverflowPolicy::parse(s).map_err(|e| e.to_string())?,
            None => default_overflow,
        };
        return match kind.as_str() {
            "noul" => {
                let (c_true, c_false) = match options.and_then(|v| v.as_object()) {
                    Some(m) => (
                        m.get("true").filter(|v| !v.is_null()),
                        m.get("false").filter(|v| !v.is_null()),
                    ),
                    None => (None, None),
                };
                eg2.prepare_noul_passes(
                    state_val,
                    q_val,
                    c_true,
                    c_false,
                    max_seq_len,
                    overflow,
                    media,
                )
                .map_err(|e| e.to_string())
            }
            "choice" => {
                let Some(opts) = options else {
                    return Err("`options` (or `criteria`) is required when kind='choice'.".to_string());
                };
                let opt_map = options_value_to_map(opts)?;
                eg2.prepare_choice_passes(
                    state_val,
                    q_val,
                    &opt_map,
                    orders,
                    max_seq_len,
                    overflow,
                    media,
                )
                .map_err(|e| e.to_string())
            }
            "score" => {
                let Some(src) = levels.or(options) else {
                    return Err("`levels` (or `criteria`) is required when kind='score'.".to_string());
                };
                match src {
                    Value::Array(arr) => eg2
                        .prepare_score_passes(state_val, q_val, arr, max_seq_len, overflow, media)
                        .map_err(|e| e.to_string()),
                    Value::Object(map) => {
                        let mut imap = IndexMap::with_capacity(map.len());
                        for (k, v) in map {
                            imap.insert(k.clone(), if v.is_null() { None } else { Some(v.clone()) });
                        }
                        eg2.prepare_score_passes_from_map(
                            state_val,
                            q_val,
                            &imap,
                            max_seq_len,
                            overflow,
                            media,
                        )
                        .map_err(|e| e.to_string())
                    }
                    _ => Err("`levels` must be an array or object.".to_string()),
                }
            }
            other => Err(format!(
                "Unknown decision kind {other:?}; expected 'choice', 'score', or 'noul'."
            )),
        };
    }
    let tok_attn = state.engine.vision_fusion_tok_attn;
    if let Value::String(s) = spec {
        return prepare_noul_passes_with_media(
            &state.engine.tokenizer,
            raw_state_ids,
            Some(&Value::String(s.clone())),
            None,
            None,
            default_max_seq_len,
            default_overflow,
            media,
            tok_attn,
        )
        .map_err(|e| e.to_string());
    }

    let Some(obj) = spec.as_object() else {
        return Err("Question specification must be a string or object.".to_string());
    };

    let q_val = obj.get("question").or_else(|| obj.get("instructions"));
    let options = obj.get("options").or_else(|| obj.get("criteria"));
    let levels = obj.get("levels");
    let raw_kind = obj
        .get("kind")
        .or_else(|| obj.get("type"))
        .and_then(|v| v.as_str())
        .or(default_kind);
    let kind = normalize_legacy_kind(raw_kind).unwrap_or_else(|| {
        if levels.is_some() {
            "score".to_string()
        } else if options.is_some() {
            "choice".to_string()
        } else {
            "noul".to_string()
        }
    });
    let orders = obj
        .get("orders")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(default_orders)
        .clamp(1, 4);
    let max_seq_len = obj
        .get("max_seq_len")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(default_max_seq_len);
    let overflow = match obj.get("on_overflow").and_then(|v| v.as_str()) {
        Some(s) => OverflowPolicy::parse(s).map_err(|e| e.to_string())?,
        None => default_overflow,
    };

    match kind.as_str() {
        "noul" => {
            let (c_true, c_false) = match options.and_then(|v| v.as_object()) {
                Some(m) => (
                    m.get("true").filter(|v| !v.is_null()),
                    m.get("false").filter(|v| !v.is_null()),
                ),
                None => (None, None),
            };
            prepare_noul_passes_with_media(
                &state.engine.tokenizer,
                raw_state_ids,
                q_val,
                c_true,
                c_false,
                max_seq_len,
                overflow,
                media,
                tok_attn,
            )
            .map_err(|e| e.to_string())
        }
        "choice" => {
            let Some(opts) = options else {
                return Err("`options` (or `criteria`) is required when kind='choice'.".to_string());
            };
            let opt_map = options_value_to_map(opts)?;
            prepare_choice_passes_with_media(
                &state.engine.tokenizer,
                raw_state_ids,
                q_val,
                &opt_map,
                orders,
                max_seq_len,
                overflow,
                media,
                tok_attn,
            )
            .map_err(|e| e.to_string())
        }
        "score" => {
            let Some(src) = levels.or(options) else {
                return Err("`levels` (or `criteria`) is required when kind='score'.".to_string());
            };
            match src {
                Value::Array(arr) => prepare_score_passes_with_media(
                    &state.engine.tokenizer,
                    raw_state_ids,
                    q_val,
                    arr,
                    max_seq_len,
                    overflow,
                    media,
                    tok_attn,
                )
                .map_err(|e| e.to_string()),
                Value::Object(map) => {
                    let mut imap = IndexMap::with_capacity(map.len());
                    for (k, v) in map {
                        imap.insert(k.clone(), if v.is_null() { None } else { Some(v.clone()) });
                    }
                    prepare_score_passes_from_map_with_media(
                        &state.engine.tokenizer,
                        raw_state_ids,
                        q_val,
                        &imap,
                        max_seq_len,
                        overflow,
                        media,
                        tok_attn,
                    )
                    .map_err(|e| e.to_string())
                }
                _ => Err("`levels` must be an array or object.".to_string()),
            }
        }
        other => Err(format!(
            "Unknown decision kind {other:?}; expected 'choice', 'score', or 'noul'."
        )),
    }
}

async fn handle_legacy_eval(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Bytes,
    default_kind: Option<&'static str>,
) -> Response {
    let req_start = Instant::now();
    if !check_bearer_auth(&headers, &state.api_keys) {
        return unauthorized();
    }

    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("Invalid JSON payload: {e}")),
    };
    let mut timings = RequestTimings {
        parse_ms: req_start.elapsed().as_secs_f64() * 1000.0,
        ..Default::default()
    };
    let Some(data_map) = parsed.as_object() else {
        return bad_request(
            "Request payload must be a JSON object containing `question`, `questions`, or `requests`.",
        );
    };

    let (payload, raw_inputs) = merge_hf_envelope(data_map);
    let orders = payload
        .get("orders")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(state.default_orders)
        .clamp(1, 4);
    let max_seq_len = payload
        .get("max_seq_len")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(state.max_seq_len);
    let overflow = match payload.get("on_overflow").and_then(|v| v.as_str()) {
        Some(s) => match OverflowPolicy::parse(s) {
            Ok(p) => p,
            Err(e) => return bad_request(e.to_string()),
        },
        None => state.on_overflow,
    };
    let parse_json_state = payload
        .get("parse_json_state")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let calibrate = payload
        .get("calibrate")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let high_res = payload
        .get("high_res")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let max_patches = payload
        .get("max_patches")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let empty_files: HashMap<String, Vec<u8>> = HashMap::new();
    let no_store = request_disallows_cache(&headers, Some(&parsed));
    let mut req_media_pool = RequestMediaPool::new(no_store, state.batcher.clone());

    // 1. Heterogeneous batch: {"requests": [...]} or {"inputs": [{...}, ...]}
    let is_list_inputs = matches!(&raw_inputs, Some(Value::Array(arr)) if arr.iter().all(|x| x.is_object()));
    if data_map.contains_key("requests") || payload.contains_key("requests") || is_list_inputs {
        let reqs_val = payload.get("requests").or(raw_inputs.as_ref());
        let Some(Value::Array(reqs)) = reqs_val else {
            return bad_request("`requests` (or list `inputs`) must be a list of decision request objects.");
        };
        if reqs.is_empty() {
            return Json(Value::Array(Vec::new())).into_response();
        }
        let mut all_passes = Vec::new();
        let mut metas = Vec::with_capacity(reqs.len());
        for item in reqs {
            let Some(item_obj) = item.as_object() else {
                return bad_request("Each entry in `requests` must be a JSON object.");
            };
            let item_assets = match extract_assets_from_payload(
                item_obj,
                state.engine.capabilities,
                &empty_files,
            ) {
                Ok(a) => a,
                Err(e) => return bad_request(e.to_string()),
            };
            let mut imgs: Vec<Vec<u8>> = item_assets.named_images.into_values().collect();
            imgs.extend(item_assets.extra_images);
            let mut auds: Vec<DecodedAudio> = item_assets.named_audios.into_values().collect();
            auds.extend(item_assets.extra_audios);
            let item_hr = item_obj
                .get("high_res")
                .and_then(|v| v.as_bool())
                .unwrap_or(high_res);
            let item_mp = item_obj
                .get("max_patches")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .or(max_patches);
            let media_ctx = match preprocess_and_encode_media_with_pool(
                &state,
                imgs,
                auds,
                item_hr,
                item_mp,
                false,
                &mut req_media_pool,
                &mut timings,
            )
            .await
            {
                Ok(m) => m,
                Err(resp) => return resp,
            };

            let req_state = item_obj.get("state").cloned().unwrap_or(Value::Null);
            let req_parse = item_obj
                .get("parse_json_state")
                .and_then(|v| v.as_bool())
                .unwrap_or(parse_json_state);
            let state_ids = match encode_state_async(&state.engine, &req_state, req_parse).await {
                Ok(ids) => ids,
                Err(e) => return bad_request(e.to_string()),
            };
            let (meta, passes) = match prepare_legacy_item(
                &state,
                &state_ids,
                &req_state,
                item,
                default_kind,
                orders,
                max_seq_len,
                overflow,
                media_ctx,
            ) {
                Ok(p) => p,
                Err(msg) => return bad_request(msg),
            };
            let start = all_passes.len();
            all_passes.extend(passes);
            metas.push((meta, start, all_passes.len()));
        }
        let t_inf = Instant::now();
        let all_logits = match state.batcher.submit_many(all_passes, calibrate).await {
            Ok(l) => l,
            Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": e.to_string()})),
        };
        timings.infer_ms += t_inf.elapsed().as_secs_f64() * 1000.0;
        let mut out = Vec::with_capacity(metas.len());
        for (meta, s, e) in metas {
            match format_legacy_answer(&meta, &all_logits[s..e]) {
                Ok(v) => out.push(v),
                Err(err) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": err.to_string()})),
            }
        }
        return attach_server_timing(Json(Value::Array(out)).into_response(), req_start, &timings);
    }

    // 2. Shared-state multi-question batch: dict (keyed) or list
    if let Some(q_val) = payload.get("questions") {
        if q_val.is_object() {
            return handle_keyed_eval_parsed(
                state,
                headers,
                Value::Object(payload),
                empty_files,
                false,
                req_start,
                timings,
            )
            .await;
        }
        if let Value::Array(q_list) = q_val {
            if q_list.is_empty() {
                return Json(Value::Array(Vec::new())).into_response();
            }
            let t_dec = Instant::now();
            let assets = match extract_assets_from_payload(
                &payload,
                state.engine.capabilities,
                &empty_files,
            ) {
                Ok(a) => a,
                Err(e) => return bad_request(e.to_string()),
            };
            timings.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            let mut imgs: Vec<Vec<u8>> = assets.named_images.into_values().collect();
            imgs.extend(assets.extra_images);
            let mut auds: Vec<DecodedAudio> = assets.named_audios.into_values().collect();
            auds.extend(assets.extra_audios);
            let media_ctx = match preprocess_and_encode_media_with_pool(
                &state,
                imgs,
                auds,
                high_res,
                max_patches,
                false,
                &mut req_media_pool,
                &mut timings,
            )
            .await
            {
                Ok(m) => m,
                Err(resp) => return resp,
            };

            let req_state = payload.get("state").cloned().unwrap_or(Value::Null);
            let state_ids = match encode_state_async(&state.engine, &req_state, parse_json_state).await {
                Ok(ids) => ids,
                Err(e) => return bad_request(e.to_string()),
            };
            let mut all_passes = Vec::new();
            let mut metas = Vec::with_capacity(q_list.len());
            for item in q_list {
                let (meta, passes) = match prepare_legacy_item(
                    &state,
                    &state_ids,
                    &req_state,
                    item,
                    default_kind,
                    orders,
                    max_seq_len,
                    overflow,
                    media_ctx.clone(),
                ) {
                    Ok(p) => p,
                    Err(msg) => return bad_request(msg),
                };
                let start = all_passes.len();
                all_passes.extend(passes);
                metas.push((meta, start, all_passes.len()));
            }
            let t_inf = Instant::now();
            let all_logits = match state.batcher.submit_many(all_passes, calibrate).await {
                Ok(l) => l,
                Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": e.to_string()})),
            };
            timings.infer_ms += t_inf.elapsed().as_secs_f64() * 1000.0;
            let mut out = Vec::with_capacity(metas.len());
            for (meta, s, e) in metas {
                match format_legacy_answer(&meta, &all_logits[s..e]) {
                    Ok(v) => out.push(v),
                    Err(err) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": err.to_string()})),
                }
            }
            return attach_server_timing(Json(Value::Array(out)).into_response(), req_start, &timings);
        }
        return bad_request("`questions` must be a dict `{qid: spec}` or a list of question strings/objects.");
    }

    // 3. Single decision: choose / verify (noul) / score / box
    if payload.get("question").is_none() && payload.get("instructions").is_none() {
        return bad_request(
            "Invalid payload: provide `question` (single decision), `questions` (ask_many / predict), or `requests` (decide_batch).",
        );
    }
    let t_dec = Instant::now();
    let assets =
        match extract_assets_from_payload(&payload, state.engine.capabilities, &empty_files) {
            Ok(a) => a,
            Err(e) => return bad_request(e.to_string()),
        };
    timings.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
    let mut imgs: Vec<Vec<u8>> = assets.named_images.into_values().collect();
    imgs.extend(assets.extra_images);
    let mut auds: Vec<DecodedAudio> = assets.named_audios.into_values().collect();
    auds.extend(assets.extra_audios);

    let single_kind = normalize_legacy_kind(
        payload
            .get("kind")
            .or_else(|| payload.get("type"))
            .and_then(|v| v.as_str())
            .or(default_kind),
    );
    if single_kind.as_deref() == Some("box") {
        if !state.engine.capabilities.box_head {
            return bad_request(
                "Box questions require a vision-language model with a box head and are not supported by this model.",
            );
        }
        let Some(first_img) = imgs.into_iter().next() else {
            return bad_request("Box questions require at least one image asset.");
        };
        let box_hr = payload
            .get("high_res")
            .and_then(|v| v.as_bool())
            .unwrap_or(max_patches.is_none());
        let p_cap = state.engine.resolve_max_patches(box_hr, max_patches);
        let engine_bpre = state.engine.clone();
        let t_bpre = Instant::now();
        let pre_img = match tokio::task::spawn_blocking(move || {
            engine_bpre.preprocess_raw_image(&first_img, p_cap)
        })
        .await
        {
            Ok(Ok(im)) => im,
            Ok(Err(e)) => return bad_request(format!("Invalid media payload: {e}")),
            Err(e) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    serde_json::json!({"detail": e.to_string()}),
                )
            }
        };
        timings.media_pre_ms += t_bpre.elapsed().as_secs_f64() * 1000.0;
        let req_state = payload.get("state").cloned().unwrap_or(Value::Null);
        let q_val = payload
            .get("question")
            .or_else(|| payload.get("instructions"))
            .cloned()
            .unwrap_or_else(|| Value::String(String::new()));
        let t_binf = Instant::now();
        let pred = match state
            .batcher
            .submit_box(req_state, q_val, pre_img, parse_json_state)
            .await
        {
            Ok(p) => p,
            Err(e) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    serde_json::json!({"detail": e.to_string()}),
                )
            }
        };
        timings.infer_ms += t_binf.elapsed().as_secs_f64() * 1000.0;
        return attach_server_timing(Json(format_box_answer(&pred, false)).into_response(), req_start, &timings);
    }

    let media_ctx = match preprocess_and_encode_media_with_pool(
        &state,
        imgs,
        auds,
        high_res,
        max_patches,
        false,
        &mut req_media_pool,
        &mut timings,
    )
    .await
    {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let req_state = payload.get("state").cloned().unwrap_or(Value::Null);
    let state_ids = match encode_state_async(&state.engine, &req_state, parse_json_state).await {
        Ok(ids) => ids,
        Err(e) => return bad_request(e.to_string()),
    };
    let spec_val = Value::Object(payload);
    let (meta, passes) = match prepare_legacy_item(
        &state,
        &state_ids,
        &req_state,
        &spec_val,
        default_kind,
        orders,
        max_seq_len,
        overflow,
        media_ctx,
    ) {
        Ok(p) => p,
        Err(msg) => return bad_request(msg),
    };
    let t_inf = Instant::now();
    let all_logits = match state.batcher.submit_many(passes, calibrate).await {
        Ok(l) => l,
        Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": e.to_string()})),
    };
    timings.infer_ms += t_inf.elapsed().as_secs_f64() * 1000.0;
    match format_legacy_answer(&meta, &all_logits) {
        Ok(v) => attach_server_timing(Json(v).into_response(), req_start, &timings),
        Err(err) => json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": err.to_string()})),
    }
}

async fn root_predict(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_legacy_eval(state, headers, body, None).await
}

async fn v1_choose(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_legacy_eval(state, headers, body, Some("choice")).await
}

async fn v1_verify(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_legacy_eval(state, headers, body, Some("noul")).await
}

async fn v1_score(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_legacy_eval(state, headers, body, Some("score")).await
}

async fn zstd_decompress_middleware(req: Request, next: Next) -> Response {
    let is_zstd = req
        .headers()
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            let low = s.trim().to_ascii_lowercase();
            low == "zstd" || low == "x-zstd"
        })
        .unwrap_or(false);

    if !is_zstd {
        return next.run(req).await;
    }

    let (mut parts, body) = req.into_parts();
    let compressed = match axum::body::to_bytes(body, MAX_BODY_BYTES).await {
        Ok(b) => b,
        Err(_) => {
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                serde_json::json!({ "detail": "Compressed request body exceeds 50 MiB limit." }),
            );
        }
    };

    let inflated = match inflate_zstd_limited(&compressed, MAX_BODY_BYTES) {
        Ok(v) => v,
        Err(ZstdError::TooLarge) => {
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                serde_json::json!({ "detail": "Decompressed zstd request body exceeds 50 MiB limit." }),
            );
        }
        Err(ZstdError::InvalidStream) => {
            return bad_request("Invalid zstd-compressed request body.");
        }
    };

    parts.headers.remove(header::CONTENT_ENCODING);
    if let Ok(len_val) = HeaderValue::from_str(&inflated.len().to_string()) {
        parts.headers.insert(header::CONTENT_LENGTH, len_val);
    }

    let new_req = Request::from_parts(parts, Body::from(inflated));
    next.run(new_req).await
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(v1_models))
        .route("/v1/systemone", post(v1_systemone))
        .route("/v1/predict", post(v1_predict))
        .route("/", post(root_predict))
        .route("/v1/decide", post(root_predict))
        .route("/v1/choose", post(v1_choose))
        .route("/v1/verify", post(v1_verify))
        .route("/v1/score", post(v1_score))
        .route("/v1/ask_many", post(root_predict))
        .route("/v1/decide_batch", post(root_predict))
        .with_state(state)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn(zstd_decompress_middleware))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use candle_core::{DType, Device};
    use http_body_util::BodyExt;
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use std::collections::HashMap;
    use tower::ServiceExt;

    use crate::batcher::BatcherConfig;

    fn bytes_of_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_synthetic_model_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();

        // Tiny 4-layer UltraBERT (hidden=32, heads=4, head_dim=8, inter=48, vocab=64)
        let vocab = 64usize;
        let hidden = 32usize;
        let inter = 48usize;
        let layers = 4usize;
        let width = 16usize;
        let sab_ffn = 32usize;

        std::fs::write(
            p.join("config.json"),
            serde_json::json!({
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 8,
                "rms_norm_eps": 1e-6,
                "attention_windows": [4, 4, null, 4],
                "rope_theta": [10000.0, 10000.0, 2560000.0, 10000.0],
                "bos_token_id": 0,
                "pad_token_id": 0
            })
            .to_string(),
        )
        .unwrap();

        std::fs::write(
            p.join("joint_head_config.json"),
            serde_json::json!({
                "kind": "hybrid_sab",
                "hidden_size": hidden,
                "num_layers": layers,
                "width": width,
                "sab_heads": 4,
                "sab_ffn": sab_ffn,
                "scalar_mix_stride": 2,
                "use_scalar_mix": true,
                "per_type_scalar_mix": true
            })
            .to_string(),
        )
        .unwrap();

        std::fs::write(
            p.join("decision_config.json"),
            serde_json::json!({
                "backbone_id": "ericlewis/herb-150m",
                "max_seq_len": 256,
                "max_position_window": 512,
                "cal_a": [0.0, 0.0, 0.0],
                "cal_b": [0.0, 0.0, 0.0]
            })
            .to_string(),
        )
        .unwrap();

        std::fs::write(
            p.join("tokenizer_config.json"),
            serde_json::json!({
                "bos_token": "<|bos|>",
                "pad_token": "<|bos|>",
                "sep_token": "<|sep|>"
            })
            .to_string(),
        )
        .unwrap();

        // Minimal WordLevel tokenizer.json
        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<|bos|>".into(), Value::from(0));
        vocab_map.insert("<|sep|>".into(), Value::from(1));
        vocab_map.insert("<|unk|>".into(), Value::from(2));
        for i in 3..vocab {
            vocab_map.insert(format!("tok{i}"), Value::from(i));
        }
        std::fs::write(
            p.join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [
                    {"id": 0, "content": "<|bos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 1, "content": "<|sep|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 2, "content": "<|unk|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": vocab_map,
                    "unk_token": "<|unk|>"
                }
            })
            .to_string(),
        )
        .unwrap();

        // Deterministic backbone tensors
        let mut bb_bufs: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        let fill = |n: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n)
                .map(|i| (((i as f32 + seed) * 0.13).sin()) * 0.05)
                .collect();
            bytes_of_f32(&v)
        };
        let ones = |n: usize| -> Vec<u8> { bytes_of_f32(&vec![1.0f32; n]) };

        bb_bufs.insert("embed_tokens.weight".into(), (vec![vocab, hidden], fill(vocab * hidden, 1.0)));
        bb_bufs.insert("norm.weight".into(), (vec![hidden], ones(hidden)));
        for i in 0..layers {
            let s = (i + 1) as f32;
            bb_bufs.insert(format!("layers.{i}.input_layernorm.weight"), (vec![hidden], ones(hidden)));
            bb_bufs.insert(format!("layers.{i}.post_attention_layernorm.weight"), (vec![hidden], ones(hidden)));
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                bb_bufs.insert(
                    format!("layers.{i}.self_attn.{proj}.weight"),
                    (vec![hidden, hidden], fill(hidden * hidden, s)),
                );
            }
            bb_bufs.insert(format!("layers.{i}.mlp.gate_proj.weight"), (vec![inter, hidden], fill(inter * hidden, s + 2.0)));
            bb_bufs.insert(format!("layers.{i}.mlp.up_proj.weight"), (vec![inter, hidden], fill(inter * hidden, s + 3.0)));
            bb_bufs.insert(format!("layers.{i}.mlp.down_proj.weight"), (vec![hidden, inter], fill(hidden * inter, s + 4.0)));
        }
        let bb_views: HashMap<&str, TensorView<'_>> = bb_bufs
            .iter()
            .map(|(k, (sh, b))| (k.as_str(), TensorView::new(StDtype::F32, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(&bb_views, None, &p.join("model.safetensors")).unwrap();

        // Deterministic head tensors (2 taps: layers 1 and 3)
        let mut hd_bufs: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        hd_bufs.insert("scalar_mix.layer_logits".into(), (vec![3, 2], bytes_of_f32(&[0.0; 6])));
        hd_bufs.insert("scalar_mix.gamma".into(), (vec![3], bytes_of_f32(&[1.0, 1.0, 1.0])));
        for i in 0..2 {
            hd_bufs.insert(format!("scalar_mix.norms.{i}.weight"), (vec![hidden], ones(hidden)));
        }
        hd_bufs.insert("span_pool.q_query".into(), (vec![hidden], fill(hidden, 5.0)));
        hd_bufs.insert("span_pool.o_query".into(), (vec![hidden], fill(hidden, 6.0)));
        hd_bufs.insert("q_proj.weight".into(), (vec![width, hidden], fill(width * hidden, 7.0)));
        hd_bufs.insert("o_proj.weight".into(), (vec![width, hidden], fill(width * hidden, 8.0)));
        hd_bufs.insert("rank_mlp.0.weight".into(), (vec![width / 2, 2], fill(width, 9.0)));
        hd_bufs.insert("rank_mlp.0.bias".into(), (vec![width / 2], bytes_of_f32(&vec![0.0; width / 2])));
        hd_bufs.insert("rank_mlp.2.weight".into(), (vec![width, width / 2], fill(width * (width / 2), 10.0)));
        hd_bufs.insert("rank_mlp.2.bias".into(), (vec![width], bytes_of_f32(&vec![0.0; width])));
        hd_bufs.insert("rank_gate".into(), (vec![], bytes_of_f32(&[0.25])));
        hd_bufs.insert("sab.norm1.weight".into(), (vec![width], ones(width)));
        hd_bufs.insert("sab.norm2.weight".into(), (vec![width], ones(width)));
        hd_bufs.insert("sab.qkv.weight".into(), (vec![3 * width, width], fill(3 * width * width, 11.0)));
        hd_bufs.insert("sab.out_proj.weight".into(), (vec![width, width], fill(width * width, 12.0)));
        hd_bufs.insert("sab.ffn_in.weight".into(), (vec![sab_ffn, width], fill(sab_ffn * width, 13.0)));
        hd_bufs.insert("sab.ffn_out.weight".into(), (vec![width, sab_ffn], fill(width * sab_ffn, 14.0)));
        hd_bufs.insert("lin_norm.weight".into(), (vec![width], ones(width)));
        hd_bufs.insert("lin_readout.weight".into(), (vec![1, width], fill(width, 15.0)));
        hd_bufs.insert("log_scale".into(), (vec![3], bytes_of_f32(&[2.4, 2.4, 2.4])));
        hd_bufs.insert("card_slope".into(), (vec![3], bytes_of_f32(&[0.0, 0.0, 0.0])));
        hd_bufs.insert("lin_gate".into(), (vec![3], bytes_of_f32(&[0.25, 0.25, 0.25])));

        let hd_views: HashMap<&str, TensorView<'_>> = hd_bufs
            .iter()
            .map(|(k, (sh, b))| (k.as_str(), TensorView::new(StDtype::F32, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(&hd_views, None, &p.join("joint_head.safetensors")).unwrap();

        dir
    }

    fn make_test_state(api_keys: Vec<String>) -> (tempfile::TempDir, Arc<AppState>) {
        let dir = make_synthetic_model_dir();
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
        let state = Arc::new(AppState {
            engine,
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys,
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        (dir, state)
    }

    async fn call_json(app: &Router, req: Request<Body>) -> (StatusCode, Value) {
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        (status, val)
    }

    #[tokio::test]
    async fn test_systemone_models_validation_errors_and_concurrent_batching() {
        let (_dir, state) = make_test_state(vec![]);
        let app = build_router(state);

        // GET /health
        let (st, body) = call_json(
            &app,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["status"], "ok");
        assert_eq!(body["backend"], "rust-candle");

        // GET /v1/models
        let (st, body) = call_json(
            &app,
            Request::builder().uri("/v1/models").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let models = body["models"].as_array().unwrap();
        assert!(models.iter().any(|m| m["name"] == "herb-150m"));
        assert!(models.iter().any(|m| m["name"] == "herb-latest"));

        // POST /v1/systemone mixed noul + choice + score
        let req_body = serde_json::json!({
            "model": "herb-latest",
            "state": "tok3 tok4 tok5",
            "questions": {
                "billing": {"type": "noul", "instructions": "tok6", "criteria": {"true": null, "false": "tok7"}},
                "tone": {"type": "choice", "instructions": "tok8", "criteria": {"angry": null, "calm": "tok9"}},
                "urgency": {"type": "score", "criteria": ["tok10", "tok11", "tok12"]}
            }
        });
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("TypeSafe-Danger-Zone-Long-Context", "true")
                .body(Body::from(req_body.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "unexpected response: {body}");
        assert_eq!(body["model"], "herb-150m");
        assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert!(body["usage"].get("output_tokens").is_none());
        let ans = body["answers"].as_object().unwrap();
        assert_eq!(ans["billing"].as_object().unwrap().len(), 2); // type, noul
        assert_eq!(ans["tone"].as_object().unwrap().len(), 4); // type, choice, confidence, probabilities
        assert_eq!(ans["urgency"].as_object().unwrap().len(), 5); // type, score, confidence, legend, probabilities
        assert!(ans["urgency"]["score"].is_f64());

        // 422 validation errors
        for bad in [
            serde_json::json!({"model": "herb-latest", "questions": {"q": {"type": "noul"}}}),
            serde_json::json!({"model": "herb-latest", "state": null, "questions": {"q": {"type": "noul"}}}),
            serde_json::json!({"model": "herb-latest", "state": "tok3", "questions": {}}),
            serde_json::json!({"model": "herb-latest", "state": "tok3", "questions": {"q": {"type": "verify"}}}),
            serde_json::json!({"model": "herb-latest", "state": "tok3", "questions": {"q": {"type": "score", "criteria": [null]}}}),
            serde_json::json!({"model": "herb-latest", "state": "tok3", "questions": {"q": {"type": "noul"}}, "assets": {}}),
        ] {
            let (st, _) = call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(bad.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "expected 422 for {bad}");
        }

        // 400 errors: unknown model, box, assets, multipart
        for bad in [
            serde_json::json!({"model": "nope", "state": "tok3", "questions": {"q": {"type": "noul"}}}),
            serde_json::json!({"model": "herb-latest", "state": "tok3", "questions": {"q": {"type": "box"}}}),
            serde_json::json!({"model": "herb-latest", "state": "tok3", "questions": {"q": {"type": "noul"}}, "assets": {"p": {"type": "image", "format": "png", "data_base64": "AA=="}}}),
        ] {
            let (st, _) = call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(bad.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 for {bad}");
        }

        let (st, mp_body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "multipart/form-data; boundary=---abc")
                .body(Body::from("-----abc--"))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(mp_body["detail"].as_str().unwrap().contains("multipart/form-data"));

        // Concurrent burst exercises DynamicBatcher coalescing
        let mut handles = Vec::new();
        for _ in 0..8 {
            let app_c = app.clone();
            let payload = req_body.to_string();
            handles.push(tokio::spawn(async move {
                call_json(
                    &app_c,
                    Request::builder()
                        .method("POST")
                        .uri("/v1/systemone")
                        .header("content-type", "application/json")
                        .body(Body::from(payload))
                        .unwrap(),
                )
                .await
            }));
        }
        for h in handles {
            let (st, res) = h.await.unwrap();
            assert_eq!(st, StatusCode::OK);
            assert_eq!(res["model"], "herb-150m");
        }
    }

    #[tokio::test]
    async fn test_bearer_auth_enforcement() {
        let (_dir, state) = make_test_state(vec!["secret-key".into()]);
        let app = build_router(state);

        let (st, _) = call_json(
            &app,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        let (st, _) = call_json(
            &app,
            Request::builder().uri("/v1/models").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);

        let (st, _) = call_json(
            &app,
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
    }

    #[tokio::test]
    async fn test_legacy_hf_endpoint_routes_and_envelopes() {
        let (_dir, state) = make_test_state(vec![]);
        let app = build_router(state);

        // POST / choose orders=4
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "state": "tok3 tok4",
                        "question": "tok5",
                        "options": {"a": "tok6", "b": "tok7", "c": "tok8"},
                        "orders": 4
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(body["type"], "choice");
        assert!(body["choice"].is_string());

        // POST / HF inputs/parameters envelope verify -> noul
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "inputs": {"state": "tok3", "question": "tok4"},
                        "parameters": {"kind": "verify"}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(body["type"], "noul");
        assert!(body["value"].is_boolean());

        // POST /v1/score
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/score")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "state": "tok3",
                        "question": "tok4",
                        "levels": ["tok5", "tok6", "tok7"]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(body["type"], "score");
        assert!(body["score"].is_string());
        assert!(body["expected"].is_f64());

        // POST / ask_many list
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/ask_many")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "state": "tok3",
                        "questions": ["tok4", {"question": "tok5", "options": {"x": "tok6", "y": "tok7"}}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(body.as_array().unwrap().len(), 2);

        // POST / decide_batch requests
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/decide_batch")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "requests": [
                            {"state": "tok3", "question": "tok4"},
                            {"state": "tok5", "question": "tok6", "options": {"a": "tok7", "b": "tok8"}}
                        ]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(body.as_array().unwrap().len(), 2);
    }

    fn make_synthetic_omni_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();

        // Tiny full Herb-Omni architecture:
        // UltraBERT: H=32, 4L, 4h, inter=48, vocab=64
        // SigLIP2: H=32, 2L, 4h, inter=64, patch_size=4, num_patches=16 (4x4 grid)
        // Dasheng: H=32, 2L, 4h, n_mels=64, patch=(64,4), target_len=16 (grid_t=4)
        // VisionFusion: d_model=16, 4h, n_basis=8, tok_attn=true
        // AudioFusion: d_model=16, 4h, n_basis=8, 1L
        // BoxHead: hidden_dim=16, 8h (GroupNorm(8,16) & GroupNorm(8,8))
        let vocab = 64usize;
        let h = 32usize;
        let inter = 48usize;
        let bb_layers = 4usize;
        let width = 16usize;
        let sab_ffn = 32usize;

        let vis_h = 32usize;
        let vis_inter = 64usize;
        let vis_layers = 2usize;
        let patch_sz = 4usize;
        let pdim = 3 * patch_sz * patch_sz; // 48
        let vis_num_patches = 16usize;

        let aud_h = 32usize;
        let aud_layers = 2usize;
        let n_mels = 64usize;
        let aud_target_len = 16usize;
        let aud_grid_t = aud_target_len / 4; // 4

        let vf_d = 16usize;
        let af_d = 16usize;
        let n_basis = 8usize;
        let box_d = 16usize;

        std::fs::write(
            p.join("config.json"),
            serde_json::json!({
                "model_type": "herb_multimodal",
                "has_audio": true,
                "has_vision_fusion": true,
                "has_audio_fusion": true,
                "has_box_head": true,
                "vision_max_num_patches": 16,
                "vision_pixel_shuffle_factor": 2,
                "vision_projector_hidden_size": 32,
                "vision_global_prefix": false,
                "vision_fusion_dim": vf_d,
                "vision_fusion_heads": 4,
                "vision_fusion_basis": n_basis,
                "vision_fusion_pyr80": true,
                "vision_fusion_tok_attn": true,
                "audio_pool_stride": 4,
                "audio_projector_hidden_size": 32,
                "audio_fusion_dim": af_d,
                "audio_fusion_heads": 4,
                "audio_fusion_basis": n_basis,
                "audio_fusion_layers": 1,
                "box_head_dim": box_d,
                "text_config": {
                    "vocab_size": vocab,
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": bb_layers,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "head_dim": 8,
                    "rms_norm_eps": 1e-6,
                    "attention_windows": [4, 4, null, 4],
                    "rope_theta": [10000.0, 10000.0, 2560000.0, 10000.0],
                    "bos_token_id": 0,
                    "pad_token_id": 0
                },
                "vision_config": {
                    "hidden_size": vis_h,
                    "intermediate_size": vis_inter,
                    "num_hidden_layers": vis_layers,
                    "num_attention_heads": 4,
                    "num_channels": 3,
                    "patch_size": patch_sz,
                    "num_patches": vis_num_patches,
                    "layer_norm_eps": 1e-6,
                    "hidden_act": "gelu_pytorch_tanh"
                },
                "audio_config": {
                    "depth": aud_layers,
                    "embed_dim": aud_h,
                    "n_mels": n_mels,
                    "num_heads": 4,
                    "patch_size": [n_mels, 4],
                    "patch_stride": [n_mels, 4],
                    "target_length": aud_target_len,
                    "mlp_ratio": 2.0
                },
                "head_config": {
                    "kind": "hybrid_sab",
                    "hidden_size": h,
                    "num_layers": bb_layers,
                    "width": width,
                    "sab_heads": 4,
                    "sab_ffn": sab_ffn,
                    "scalar_mix_stride": 2,
                    "use_scalar_mix": true,
                    "per_type_scalar_mix": true
                },
                "decision_config": {
                    "backbone_id": "ericlewis/herb-150m",
                    "max_seq_len": 256,
                    "max_position_window": 512,
                    "cal_a": [0.0, 0.0, 0.0],
                    "cal_b": [0.0, 0.0, 0.0]
                }
            })
            .to_string(),
        )
        .unwrap();

        std::fs::write(
            p.join("tokenizer_config.json"),
            serde_json::json!({
                "bos_token": "<|bos|>",
                "pad_token": "<|bos|>",
                "sep_token": "<|sep|>"
            })
            .to_string(),
        )
        .unwrap();

        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<|bos|>".into(), Value::from(0));
        vocab_map.insert("<|sep|>".into(), Value::from(1));
        vocab_map.insert("<|unk|>".into(), Value::from(2));
        for i in 3..vocab {
            vocab_map.insert(format!("tok{i}"), Value::from(i));
        }
        std::fs::write(
            p.join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [
                    {"id": 0, "content": "<|bos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 1, "content": "<|sep|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 2, "content": "<|unk|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": null,
                "model": { "type": "WordLevel", "vocab": vocab_map, "unk_token": "<|unk|>" }
            })
            .to_string(),
        )
        .unwrap();

        let mut bufs: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        let fill = |n: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n).map(|i| (((i as f32 + seed) * 0.17).sin()) * 0.05).collect();
            bytes_of_f32(&v)
        };
        let ones = |n: usize| -> Vec<u8> { bytes_of_f32(&vec![1.0f32; n]) };
        let zeros = |n: usize| -> Vec<u8> { bytes_of_f32(&vec![0.0f32; n]) };
        let add_lin = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, k: &str, out_d: usize, in_d: usize, seed: f32| {
            m.insert(format!("{k}.weight"), (vec![out_d, in_d], fill(out_d * in_d, seed)));
            m.insert(format!("{k}.bias"), (vec![out_d], zeros(out_d)));
        };
        let add_ln = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, k: &str, d: usize| {
            m.insert(format!("{k}.weight"), (vec![d], ones(d)));
            m.insert(format!("{k}.bias"), (vec![d], zeros(d)));
        };

        // 1. backbone.*
        bufs.insert("backbone.embed_tokens.weight".into(), (vec![vocab, h], fill(vocab * h, 1.0)));
        bufs.insert("backbone.norm.weight".into(), (vec![h], ones(h)));
        for i in 0..bb_layers {
            let s = (i + 1) as f32;
            bufs.insert(format!("backbone.layers.{i}.input_layernorm.weight"), (vec![h], ones(h)));
            bufs.insert(format!("backbone.layers.{i}.post_attention_layernorm.weight"), (vec![h], ones(h)));
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                bufs.insert(format!("backbone.layers.{i}.self_attn.{proj}.weight"), (vec![h, h], fill(h * h, s)));
            }
            bufs.insert(format!("backbone.layers.{i}.mlp.gate_proj.weight"), (vec![inter, h], fill(inter * h, s + 2.0)));
            bufs.insert(format!("backbone.layers.{i}.mlp.up_proj.weight"), (vec![inter, h], fill(inter * h, s + 3.0)));
            bufs.insert(format!("backbone.layers.{i}.mlp.down_proj.weight"), (vec![h, inter], fill(h * inter, s + 4.0)));
        }

        // 2. head.*
        bufs.insert("head.scalar_mix.layer_logits".into(), (vec![3, 2], zeros(6)));
        bufs.insert("head.scalar_mix.gamma".into(), (vec![3], ones(3)));
        for i in 0..2 {
            bufs.insert(format!("head.scalar_mix.norms.{i}.weight"), (vec![h], ones(h)));
        }
        bufs.insert("head.span_pool.q_query".into(), (vec![h], fill(h, 5.0)));
        bufs.insert("head.span_pool.o_query".into(), (vec![h], fill(h, 6.0)));
        bufs.insert("head.q_proj.weight".into(), (vec![width, h], fill(width * h, 7.0)));
        bufs.insert("head.o_proj.weight".into(), (vec![width, h], fill(width * h, 8.0)));
        add_lin(&mut bufs, "head.rank_mlp.0", width / 2, 2, 9.0);
        add_lin(&mut bufs, "head.rank_mlp.2", width, width / 2, 10.0);
        bufs.insert("head.rank_gate".into(), (vec![], bytes_of_f32(&[0.25])));
        bufs.insert("head.sab.norm1.weight".into(), (vec![width], ones(width)));
        bufs.insert("head.sab.norm2.weight".into(), (vec![width], ones(width)));
        bufs.insert("head.sab.qkv.weight".into(), (vec![3 * width, width], fill(3 * width * width, 11.0)));
        bufs.insert("head.sab.out_proj.weight".into(), (vec![width, width], fill(width * width, 12.0)));
        bufs.insert("head.sab.ffn_in.weight".into(), (vec![sab_ffn, width], fill(sab_ffn * width, 13.0)));
        bufs.insert("head.sab.ffn_out.weight".into(), (vec![width, sab_ffn], fill(width * sab_ffn, 14.0)));
        bufs.insert("head.lin_norm.weight".into(), (vec![width], ones(width)));
        bufs.insert("head.lin_readout.weight".into(), (vec![1, width], fill(width, 15.0)));
        bufs.insert("head.log_scale".into(), (vec![3], bytes_of_f32(&[2.4, 2.4, 2.4])));
        bufs.insert("head.card_slope".into(), (vec![3], zeros(3)));
        bufs.insert("head.lin_gate".into(), (vec![3], bytes_of_f32(&[0.25, 0.25, 0.25])));

        // 3. vision_encoder.* & vision_projector.* & img_start/end_embed
        add_lin(&mut bufs, "vision_encoder.embeddings.patch_embedding", vis_h, pdim, 20.0);
        bufs.insert("vision_encoder.embeddings.position_embedding.weight".into(), (vec![vis_num_patches, vis_h], fill(vis_num_patches * vis_h, 21.0)));
        for i in 0..vis_layers {
            let pref = format!("vision_encoder.encoder.layers.{i}");
            add_ln(&mut bufs, &format!("{pref}.layer_norm1"), vis_h);
            add_ln(&mut bufs, &format!("{pref}.layer_norm2"), vis_h);
            for p_name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                add_lin(&mut bufs, &format!("{pref}.self_attn.{p_name}"), vis_h, vis_h, 22.0 + i as f32);
            }
            add_lin(&mut bufs, &format!("{pref}.mlp.fc1"), vis_inter, vis_h, 23.0 + i as f32);
            add_lin(&mut bufs, &format!("{pref}.mlp.fc2"), vis_h, vis_inter, 24.0 + i as f32);
        }
        add_ln(&mut bufs, "vision_encoder.post_layernorm", vis_h);
        add_ln(&mut bufs, "vision_projector.norm", vis_h * 4);
        add_lin(&mut bufs, "vision_projector.fc1", 32, vis_h * 4, 25.0);
        add_lin(&mut bufs, "vision_projector.fc2", h, 32, 26.0);
        bufs.insert("vision_projector.out_scale".into(), (vec![], bytes_of_f32(&[0.05])));
        bufs.insert("img_start_embed".into(), (vec![1, 1, h], fill(h, 27.0)));
        bufs.insert("img_end_embed".into(), (vec![1, 1, h], fill(h, 28.0)));

        // 4. vision_fusion.*
        add_lin(&mut bufs, "vision_fusion.Wq_o", vf_d, h, 30.0);
        add_lin(&mut bufs, "vision_fusion.Wk_o", vf_d, vis_h, 31.0);
        add_lin(&mut bufs, "vision_fusion.Wv_o", vf_d, vis_h, 32.0);
        add_ln(&mut bufs, "vision_fusion.Wq_q.0", h);
        add_lin(&mut bufs, "vision_fusion.Wq_q.1", vf_d, h, 33.0);
        add_lin(&mut bufs, "vision_fusion.Wk_q", vf_d, vis_h, 34.0);
        add_lin(&mut bufs, "vision_fusion.Wv_q", vf_d, vis_h, 35.0);
        bufs.insert("vision_fusion.img_idx_k.weight".into(), (vec![8, vf_d], fill(8 * vf_d, 36.0)));
        add_lin(&mut bufs, "vision_fusion.Wout.0", 512, vf_d * 2 + h, 37.0);
        add_lin(&mut bufs, "vision_fusion.Wout.2", n_basis, 512, 38.0);
        add_ln(&mut bufs, "vision_fusion.q_router.0", h);
        add_lin(&mut bufs, "vision_fusion.q_router.1", vf_d, h, 39.0);
        add_lin(&mut bufs, "vision_fusion.q_router.3", n_basis, vf_d, 40.0);
        bufs.insert("vision_fusion.qt_embed.weight".into(), (vec![3, n_basis], fill(3 * n_basis, 41.0)));
        add_lin(&mut bufs, "vision_fusion.o_tok_gate", 1, vf_d + h, 42.0);
        add_lin(&mut bufs, "vision_fusion.q_tok_gate", 1, vf_d + h, 43.0);
        add_lin(&mut bufs, "vision_fusion.q_tok_match.0", vf_d, vf_d + h, 44.0);
        add_lin(&mut bufs, "vision_fusion.q_tok_match.2", vf_d, vf_d, 45.0);

        // 5. audio_encoder.* & audio_projector.* & aud_start/end_embed
        bufs.insert("audio_encoder.init_bn.1.weight".into(), (vec![n_mels], ones(n_mels)));
        bufs.insert("audio_encoder.init_bn.1.bias".into(), (vec![n_mels], zeros(n_mels)));
        bufs.insert("audio_encoder.init_bn.1.running_mean".into(), (vec![n_mels], zeros(n_mels)));
        bufs.insert("audio_encoder.init_bn.1.running_var".into(), (vec![n_mels], ones(n_mels)));
        bufs.insert("audio_encoder.patch_embed.proj.weight".into(), (vec![aud_h, 1, n_mels, 4], fill(aud_h * n_mels * 4, 50.0)));
        bufs.insert("audio_encoder.patch_embed.proj.bias".into(), (vec![aud_h], zeros(aud_h)));
        bufs.insert("audio_encoder.time_pos_embed".into(), (vec![1, aud_h, 1, aud_grid_t], fill(aud_h * aud_grid_t, 51.0)));
        bufs.insert("audio_encoder.freq_pos_embed".into(), (vec![1, aud_h, 1, 1], fill(aud_h, 52.0)));
        for i in 0..aud_layers {
            let pref = format!("audio_encoder.blocks.{i}");
            add_ln(&mut bufs, &format!("{pref}.norm1"), aud_h);
            add_ln(&mut bufs, &format!("{pref}.norm2"), aud_h);
            add_lin(&mut bufs, &format!("{pref}.attn.qkv"), 3 * aud_h, aud_h, 53.0 + i as f32);
            add_lin(&mut bufs, &format!("{pref}.attn.proj"), aud_h, aud_h, 54.0 + i as f32);
            add_lin(&mut bufs, &format!("{pref}.mlp.fc1"), aud_h * 2, aud_h, 55.0 + i as f32);
            add_lin(&mut bufs, &format!("{pref}.mlp.fc2"), aud_h, aud_h * 2, 56.0 + i as f32);
        }
        add_ln(&mut bufs, "audio_encoder.norm", aud_h);
        add_ln(&mut bufs, "audio_projector.norm", aud_h);
        add_lin(&mut bufs, "audio_projector.fc1", 32, aud_h, 57.0);
        add_lin(&mut bufs, "audio_projector.fc2", h, 32, 58.0);
        bufs.insert("audio_projector.out_scale".into(), (vec![], bytes_of_f32(&[0.05])));
        bufs.insert("aud_start_embed".into(), (vec![1, 1, h], fill(h, 59.0)));
        bufs.insert("aud_end_embed".into(), (vec![1, 1, h], fill(h, 60.0)));

        // 6. audio_fusion.*
        add_ln(&mut bufs, "audio_fusion.aud_ln", aud_h);
        add_lin(&mut bufs, "audio_fusion.aud_in", af_d, aud_h, 61.0);
        add_ln(&mut bufs, "audio_fusion.blocks.0.ln1", af_d);
        add_lin(&mut bufs, "audio_fusion.blocks.0.qkv", 3 * af_d, af_d, 62.0);
        add_lin(&mut bufs, "audio_fusion.blocks.0.proj", af_d, af_d, 63.0);
        add_ln(&mut bufs, "audio_fusion.blocks.0.ln2", af_d);
        add_lin(&mut bufs, "audio_fusion.blocks.0.ffn.0", af_d * 2, af_d, 64.0);
        add_lin(&mut bufs, "audio_fusion.blocks.0.ffn.2", af_d, af_d * 2, 65.0);
        add_ln(&mut bufs, "audio_fusion.aud_out_ln", af_d);
        add_lin(&mut bufs, "audio_fusion.Wq_o_raw", af_d, h, 66.0);
        add_ln(&mut bufs, "audio_fusion.Wq_o_ctx.0", h);
        add_lin(&mut bufs, "audio_fusion.Wq_o_ctx.1", af_d, h, 67.0);
        add_lin(&mut bufs, "audio_fusion.Wk_o", af_d, af_d, 68.0);
        add_lin(&mut bufs, "audio_fusion.Wv_o", af_d, af_d, 69.0);
        add_lin(&mut bufs, "audio_fusion.o_tok_gate", 1, af_d + h, 70.0);
        add_ln(&mut bufs, "audio_fusion.Wq_q.0", h);
        add_lin(&mut bufs, "audio_fusion.Wq_q.1", af_d, h, 71.0);
        add_lin(&mut bufs, "audio_fusion.Wk_q", af_d, af_d, 72.0);
        add_lin(&mut bufs, "audio_fusion.Wv_q", af_d, af_d, 73.0);
        add_lin(&mut bufs, "audio_fusion.q_tok_gate", 1, af_d + h, 74.0);
        add_lin(&mut bufs, "audio_fusion.av_vis_k", af_d, vis_h, 75.0);
        add_lin(&mut bufs, "audio_fusion.av_vis_v", af_d, vis_h, 76.0);
        add_lin(&mut bufs, "audio_fusion.av_a2v_q", af_d, af_d, 77.0);
        add_lin(&mut bufs, "audio_fusion.av_o_proj", af_d, af_d * 2, 78.0);
        bufs.insert("audio_fusion.av_gate".into(), (vec![], bytes_of_f32(&[0.25])));
        add_lin(&mut bufs, "audio_fusion.Wout.0", 512, af_d * 4 + h, 79.0);
        add_lin(&mut bufs, "audio_fusion.Wout.2", n_basis, 512, 80.0);
        add_ln(&mut bufs, "audio_fusion.q_router.0", h);
        add_lin(&mut bufs, "audio_fusion.q_router.1", af_d, h, 81.0);
        add_lin(&mut bufs, "audio_fusion.q_router.3", n_basis, af_d, 82.0);
        bufs.insert("audio_fusion.qt_embed.weight".into(), (vec![3, n_basis], fill(3 * n_basis, 83.0)));

        // 7. box_head.*
        add_ln(&mut bufs, "box_head.vis_proj.0", vis_h);
        add_lin(&mut bufs, "box_head.vis_proj.1", box_d, vis_h, 90.0);
        bufs.insert("box_head.vis_raw_proj.weight".into(), (vec![box_d, vis_h], fill(box_d * vis_h, 91.0)));
        add_lin(&mut bufs, "box_head.mag_proj", box_d, 1, 92.0);
        add_ln(&mut bufs, "box_head.ctx_proj.0", h);
        add_lin(&mut bufs, "box_head.ctx_proj.1", box_d, h, 93.0);
        add_ln(&mut bufs, "box_head.q_proj.0", h);
        add_lin(&mut bufs, "box_head.q_proj.1", box_d, h, 94.0);
        add_ln(&mut bufs, "box_head.q_raw_proj.0", h);
        add_lin(&mut bufs, "box_head.q_raw_proj.1", box_d, h, 95.0);
        add_lin(&mut bufs, "box_head.coord_proj.0", box_d, 4, 96.0);
        add_lin(&mut bufs, "box_head.coord_proj.2", box_d, box_d, 97.0);
        add_lin(&mut bufs, "box_head.align_v", box_d, box_d, 98.0);
        add_lin(&mut bufs, "box_head.align_q", box_d, box_d, 99.0);
        bufs.insert("box_head.align_bias".into(), (vec![], bytes_of_f32(&[-2.0])));
        for (attn_k, norm_k, ffn_k, sd) in [
            ("box_head.xattn1", "box_head.xnorm1", "box_head.xffn1", 100.0),
            ("box_head.v_sattn", "box_head.v_snorm", "box_head.v_sffn", 105.0),
            ("box_head.xattn2", "box_head.xnorm2", "box_head.xffn2", 110.0),
        ] {
            bufs.insert(format!("{attn_k}.in_proj_weight"), (vec![3 * box_d, box_d], fill(3 * box_d * box_d, sd)));
            bufs.insert(format!("{attn_k}.in_proj_bias"), (vec![3 * box_d], zeros(3 * box_d)));
            add_lin(&mut bufs, &format!("{attn_k}.out_proj"), box_d, box_d, sd + 1.0);
            add_ln(&mut bufs, norm_k, box_d);
            add_ln(&mut bufs, &format!("{ffn_k}.0"), box_d);
            add_lin(&mut bufs, &format!("{ffn_k}.1"), box_d * 2, box_d, sd + 2.0);
            add_lin(&mut bufs, &format!("{ffn_k}.3"), box_d, box_d * 2, sd + 3.0);
        }
        add_lin(&mut bufs, "box_head.q_film", box_d * 2, box_d, 115.0);
        for (ck, sd) in [("box_head.conv1", 116.0), ("box_head.conv2", 120.0)] {
            bufs.insert(format!("{ck}.dw.weight"), (vec![box_d, 1, 3, 3], fill(box_d * 9, sd)));
            bufs.insert(format!("{ck}.dw.bias"), (vec![box_d], zeros(box_d)));
            add_ln(&mut bufs, &format!("{ck}.gn"), box_d);
            bufs.insert(format!("{ck}.pw1.weight"), (vec![box_d * 2, box_d, 1, 1], fill(box_d * box_d * 2, sd + 1.0)));
            bufs.insert(format!("{ck}.pw1.bias"), (vec![box_d * 2], zeros(box_d * 2)));
            bufs.insert(format!("{ck}.pw2.weight"), (vec![box_d, box_d * 2, 1, 1], fill(box_d * box_d * 2, sd + 2.0)));
            bufs.insert(format!("{ck}.pw2.bias"), (vec![box_d], zeros(box_d)));
        }
        bufs.insert("box_head.mask_head.0.weight".into(), (vec![box_d / 2, box_d + 1, 3, 3], fill((box_d / 2) * (box_d + 1) * 9, 125.0)));
        bufs.insert("box_head.mask_head.0.bias".into(), (vec![box_d / 2], zeros(box_d / 2)));
        add_ln(&mut bufs, "box_head.mask_head.1", box_d / 2);
        bufs.insert("box_head.mask_head.3.weight".into(), (vec![1, box_d / 2, 1, 1], fill(box_d / 2, 126.0)));
        bufs.insert("box_head.mask_head.3.bias".into(), (vec![1], zeros(1)));
        let edge_in = box_d * 3 + 2;
        for (ek, sd) in [("box_head.y_head", 130.0), ("box_head.x_head", 135.0)] {
            add_ln(&mut bufs, &format!("{ek}.0"), edge_in);
            add_lin(&mut bufs, &format!("{ek}.1"), box_d, edge_in, sd);
            add_lin(&mut bufs, &format!("{ek}.3"), 4, box_d, sd + 1.0);
        }
        let conf_in = box_d * 2 + 10;
        add_ln(&mut bufs, "box_head.conf_head.0", conf_in);
        add_lin(&mut bufs, "box_head.conf_head.1", box_d, conf_in, 140.0);
        add_lin(&mut bufs, "box_head.conf_head.3", 1, box_d, 141.0);

        let views: HashMap<&str, TensorView<'_>> = bufs
            .iter()
            .map(|(k, (sh, b))| (k.as_str(), TensorView::new(StDtype::F32, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(&views, None, &p.join("model.safetensors")).unwrap();
        dir
    }

    fn make_tiny_png(r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut img = image::RgbImage::new(16, 16);
        for p in img.pixels_mut() {
            *p = image::Rgb([r, g, b]);
        }
        let mut out = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    fn make_tiny_wav() -> Vec<u8> {
        let n_samples = 1600u32;
        let data_bytes = n_samples * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&(16000u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n_samples {
            let s = ((2.0 * std::f64::consts::PI * 440.0 * (i as f64) / 16000.0).sin() * 14000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    #[tokio::test]
    async fn test_omni_multimodal_zstd_multipart_av_and_box() {
        use base64::Engine as _;

        let dir = make_synthetic_omni_dir();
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
        let state = Arc::new(AppState {
            engine,
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);

        // 1. /health reports full multimodal capabilities
        let (st, h) = call_json(
            &app,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(h["model"], "herb-omni");
        assert_eq!(h["capabilities"]["vision"], true);
        assert_eq!(h["capabilities"]["audio"], true);
        assert_eq!(h["capabilities"]["box"], true);

        // 2. JSON + Content-Encoding: zstd with base64 PNG + WAV + Choice + Noul + Box
        let png_b64 = base64::engine::general_purpose::STANDARD.encode(make_tiny_png(220, 40, 40));
        let wav_b64 = base64::engine::general_purpose::STANDARD.encode(make_tiny_wav());
        let json_payload = serde_json::json!({
            "model": "herb-omni",
            "state": {"img": "image_0", "clip": "audio_0", "note": "tok3"},
            "assets": {
                "image_0": {"type": "image", "format": "png", "data_base64": png_b64},
                "audio_0": {"type": "audio", "format": "wav", "data_base64": wav_b64}
            },
            "questions": {
                "av_choice": {"type": "choice", "instructions": "tok4", "criteria": {"red": "tok5", "blue": "tok6"}},
                "av_noul": {"type": "noul", "instructions": "tok7"},
                "locate": {"type": "box", "instructions": "tok8 `img`"}
            }
        });
        let compressed = zstd::stream::encode_all(
            std::io::Cursor::new(json_payload.to_string().as_bytes()),
            3,
        )
        .unwrap();
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("content-encoding", "zstd")
                .header("TypeSafe-Danger-Zone-Images", "true")
                .body(Body::from(compressed))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "unexpected zstd AV+Box response: {body}");
        assert_eq!(body["model"], "herb-omni");
        let ans = body["answers"].as_object().unwrap();
        assert_eq!(ans["av_choice"]["type"], "choice");
        assert_eq!(ans["av_noul"]["type"], "noul");
        assert_eq!(ans["locate"]["type"], "box");
        assert!(ans["locate"]["box"]["top"].is_f64());
        assert!(ans["locate"]["box"]["bottom"].is_f64());
        assert!(ans["locate"]["box"]["left"].is_f64());
        assert!(ans["locate"]["box"]["right"].is_f64());
        assert!(ans["locate"]["confidence"].is_f64());
        // Strict OpenAPI 3.1.0 BoxAnswer has ONLY {type, box, confidence}
        assert_eq!(ans["locate"].as_object().unwrap().len(), 3);

        // 3. Multipart/form-data + Content-Encoding: zstd with 2 images & backtick routing
        let boundary = "----TestForgeOmniBoundary";
        let req_meta = serde_json::json!({
            "model": "herb-omni-latest",
            "state": {"before": "img_a", "after": "img_b"},
            "assets": {
                "img_a": {"type": "image", "format": "png", "part": "file_a"},
                "img_b": {"type": "image", "format": "png", "part": "file_b"}
            },
            "questions": {
                "diff": {"type": "noul", "instructions": "tok9"},
                "box_after": {"type": "box", "instructions": "tok10 `after`"}
            }
        });
        let mut mp_raw = Vec::new();
        mp_raw.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"request\"\r\nContent-Type: application/json\r\n\r\n{}\r\n", req_meta).as_bytes());
        mp_raw.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file_a\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
        mp_raw.extend_from_slice(&make_tiny_png(10, 200, 10));
        mp_raw.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file_b\"; filename=\"b.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
        mp_raw.extend_from_slice(&make_tiny_png(10, 10, 220));
        mp_raw.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let mp_zstd = zstd::stream::encode_all(std::io::Cursor::new(&mp_raw), 3).unwrap();
        let (st, mp_res) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", format!("multipart/form-data; boundary={boundary}"))
                .header("content-encoding", "zstd")
                .body(Body::from(mp_zstd))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "unexpected multipart+zstd response: {mp_res}");
        assert_eq!(mp_res["answers"]["diff"]["type"], "noul");
        assert_eq!(mp_res["answers"]["box_after"]["type"], "box");

        // 4. Server-Timing header & concurrent media batching parity check
        let resp_st = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(json_payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_st.status(), StatusCode::OK);
        let st_hdr = resp_st
            .headers()
            .get("server-timing")
            .and_then(|v| v.to_str().ok())
            .expect("missing Server-Timing header");
        for metric in ["parse;dur=", "decode;dur=", "media_pre;dur=", "media_enc;dur=", "infer;dur=", "total;dur="] {
            assert!(st_hdr.contains(metric), "Server-Timing missing {metric}: {st_hdr}");
        }
        let seq_bytes = resp_st.into_body().collect().await.unwrap().to_bytes();
        let seq_val: Value = serde_json::from_slice(&seq_bytes).unwrap();
        let seq_p_red = seq_val["answers"]["av_choice"]["probabilities"]["red"].as_f64().unwrap();

        let mut media_handles = Vec::new();
        for _ in 0..6 {
            let app_c = app.clone();
            let body_s = json_payload.to_string();
            media_handles.push(tokio::spawn(async move {
                call_json(
                    &app_c,
                    Request::builder()
                        .method("POST")
                        .uri("/v1/systemone")
                        .header("content-type", "application/json")
                        .body(Body::from(body_s))
                        .unwrap(),
                )
                .await
            }));
        }
        for h in media_handles {
            let (st, res) = h.await.unwrap();
            assert_eq!(st, StatusCode::OK);
            let p_red = res["answers"]["av_choice"]["probabilities"]["red"].as_f64().unwrap();
            assert!(
                (p_red - seq_p_red).abs() < 1e-4,
                "batched media output drifted: batched={p_red} vs seq={seq_p_red}"
            );
        }

        // 5. Corrupt zstd returns HTTP 400
        let (st, err_body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("content-encoding", "zstd")
                .body(Body::from("not-valid-zstd"))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400: {err_body}");
    }

    #[test]
    fn test_logit_top2_margin() {
        assert_eq!(logit_top2_margin(&[]), None);
        assert_eq!(logit_top2_margin(&[1.0]), None);
        assert!((logit_top2_margin(&[3.5, 1.0, 2.0]).unwrap() - 1.5).abs() < 1e-6);
        assert!((logit_top2_margin(&[-1.0, -1.0, -2.0]).unwrap() - 0.0).abs() < 1e-6);
        assert!((logit_top2_margin(&[0.5, 4.0]).unwrap() - 3.5).abs() < 1e-6);
    }

    #[test]
    fn test_select_box_target_and_exemplars_preserves_state_scene() {
        let img_keys = vec!["shelf_liquids".to_string(), "water_molecule".to_string()];
        let state_img_keys = vec!["shelf_liquids".to_string()];
        let shared_img_keys = state_img_keys.clone();
        let state_paths = HashMap::new();
        let leaf_paths = HashMap::new();

        // Cross-reference box: state holds scene, instructions reference exemplar -> keep state as target!
        let (target, exemplars) = select_box_target_and_exemplars(
            &Value::String("Where is <water_molecule>?".into()),
            &img_keys,
            &state_img_keys,
            &shared_img_keys,
            &state_paths,
            &leaf_paths,
        );
        assert_eq!(target, "shelf_liquids");
        assert_eq!(exemplars, vec!["water_molecule".to_string()]);

        // Multi-scene selection: both images in state, instructions pick <img2> -> target is img2!
        let two_keys = vec!["img1".to_string(), "img2".to_string()];
        let (target2, exemplars2) = select_box_target_and_exemplars(
            &Value::String("Locate the dog in <img2>".into()),
            &two_keys,
            &two_keys,
            &two_keys,
            &state_paths,
            &leaf_paths,
        );
        assert_eq!(target2, "img2");
        assert!(exemplars2.is_empty());

        // Question-local canvas via preposition: "the dog in 77b0d4a1-poster" -> target is poster!
        let three_keys = vec![
            "a3f1c2e8-found".to_string(),
            "6e1d0b7c-kitchen".to_string(),
            "77b0d4a1-poster".to_string(),
        ];
        let st_two = vec!["a3f1c2e8-found".to_string(), "6e1d0b7c-kitchen".to_string()];
        let (target3, exemplars3) = select_box_target_and_exemplars(
            &Value::String("the dog in 77b0d4a1-poster".into()),
            &three_keys,
            &st_two,
            &st_two,
            &state_paths,
            &leaf_paths,
        );
        assert_eq!(target3, "77b0d4a1-poster");
        assert!(exemplars3.is_empty());
    }

    #[test]
    fn test_should_defer_adaptive_orders_crossover() {
        // Single-order or disabled margin never defers
        assert!(!should_defer_adaptive_orders(1, 2.0, 512, 4096));
        assert!(!should_defer_adaptive_orders(2, 0.0, 512, 4096));
        // Short prompts at or below inline threshold batch inline in 1 GPU call
        assert!(!should_defer_adaptive_orders(2, 2.0, 512, 160));
        assert!(!should_defer_adaptive_orders(2, 2.0, 512, 512));
        // Long prompts above threshold defer extra permutations behind margin gating
        assert!(should_defer_adaptive_orders(2, 2.0, 512, 513));
        assert!(should_defer_adaptive_orders(2, 2.0, 512, 3000));
        // inline_max = 0 restores pure 2-pass adaptive gating for any non-empty prompt
        assert!(should_defer_adaptive_orders(2, 2.0, 0, 1));
    }

    #[tokio::test]
    async fn test_orders_inline_crossover_systemone_parity() {
        let (_dir, base_state) = make_test_state(vec![]);
        let make_router_with = |inline_max: usize| {
            let st = Arc::new(AppState {
                engine: base_state.engine.clone(),
                batcher: base_state.batcher.clone(),
                default_orders: 2,
                orders_margin: 100.0, // forces pass-2 when deferred
                orders_inline_max_tokens: inline_max,
                max_seq_len: 256,
                standard_max_seq_len: None,
                long_context_max_seq_len: Some(256),
                on_overflow: OverflowPolicy::Truncate,
                api_keys: vec![],
                device_label: "cpu".into(),
            accel: Default::default(),
            });
            build_router(st)
        };
        let app_inline = make_router_with(512);
        let app_defer = make_router_with(0);
        let payload = serde_json::json!({
            "model": "herb-150m",
            "state": "invoice paid via wire transfer",
            "questions": {
                "method": {
                    "type": "choice",
                    "instructions": "Select payment method",
                    "criteria": {
                        "wire": "wire transfer",
                        "ach": "ACH bank transfer",
                        "card": "credit card"
                    }
                }
            }
        });
        let req_a = Request::builder()
            .method("POST")
            .uri("/v1/systemone")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let req_b = Request::builder()
            .method("POST")
            .uri("/v1/systemone")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let (st_a, body_a) = call_json(&app_inline, req_a).await;
        let (st_b, body_b) = call_json(&app_defer, req_b).await;
        assert_eq!(st_a, StatusCode::OK);
        assert_eq!(st_b, StatusCode::OK);
        assert_eq!(body_a["answers"]["method"]["choice"], body_b["answers"]["method"]["choice"]);
        let ca = body_a["answers"]["method"]["confidence"].as_f64().unwrap();
        let cb = body_b["answers"]["method"]["confidence"].as_f64().unwrap();
        assert!((ca - cb).abs() < 1e-5, "inline={ca} vs defer={cb}");
    }

    #[tokio::test]
    async fn test_multi_box_batch_matches_single_box_parity() {
        use base64::Engine as _;

        let dir = make_synthetic_omni_dir();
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
        let state = Arc::new(AppState {
            engine,
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);
        let png_b64 = base64::engine::general_purpose::STANDARD.encode(make_tiny_png(60, 180, 90));

        // 1. Single batched multi-box request with 3 distinct box questions sharing 1 image
        let multi_payload = serde_json::json!({
            "model": "herb-omni",
            "state": "<shelf>",
            "assets": { "shelf": { "type": "image", "data_base64": png_b64 } },
            "questions": {
                "b1": { "type": "box", "instructions": "top left box" },
                "b2": { "type": "box", "instructions": "bottom right item" },
                "b3": { "type": "box", "instructions": "center bottle" }
            }
        });
        let (st_m, body_m) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("TypeSafe-Danger-Zone-Images", "true")
                .body(Body::from(multi_payload.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_m, StatusCode::OK);

        // 2. Compare each question against an individual single-box request
        for (qid, instr) in [
            ("b1", "top left box"),
            ("b2", "bottom right item"),
            ("b3", "center bottle"),
        ] {
            let single_payload = serde_json::json!({
                "model": "herb-omni",
                "state": "<shelf>",
                "assets": { "shelf": { "type": "image", "data_base64": png_b64 } },
                "questions": {
                    "b": { "type": "box", "instructions": instr }
                }
            });
            let (st_s, body_s) = call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .header("TypeSafe-Danger-Zone-Images", "true")
                    .body(Body::from(single_payload.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st_s, StatusCode::OK);
            let bm = &body_m["answers"][qid];
            let bs = &body_s["answers"]["b"];
            for coord in ["top", "left", "bottom", "right"] {
                let vm = bm["box"][coord].as_f64().unwrap();
                let vs = bs["box"][coord].as_f64().unwrap();
                assert!(
                    (vm - vs).abs() < 1e-4,
                    "{qid}.{coord} mismatch: batched={vm} vs single={vs}"
                );
            }
            let cm = bm["confidence"].as_f64().unwrap();
            let cs = bs["confidence"].as_f64().unwrap();
            assert!((cm - cs).abs() < 1e-4, "{qid}.conf mismatch: {cm} vs {cs}");
        }
    }

    fn write_synthetic_span_adapter(adapters_dir: &std::path::Path, mode: &str) {
        std::fs::create_dir_all(adapters_dir).unwrap();
        let hidden = 32usize;
        let inter = 48usize;
        let layers = 4usize;
        let rank = 2usize;
        let proj_dim = 8usize;
        let max_span_tokens = 8usize;

        let mut bufs: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        let add_zeros = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, name: String, shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            m.insert(name, (shape, bytes_of_f32(&vec![0.0f32; n])));
        };
        let add_small = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, name: String, shape: Vec<usize>, v: f32| {
            let n: usize = shape.iter().product();
            m.insert(name, (shape, bytes_of_f32(&vec![v; n])));
        };

        for l in 0..layers {
            for proj in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
            ] {
                add_small(&mut bufs, format!("backbone.layers.{l}.{proj}.lora_A"), vec![rank, hidden], 0.01);
                add_small(&mut bufs, format!("backbone.layers.{l}.{proj}.lora_B"), vec![hidden, rank], 0.01);
            }
            add_small(&mut bufs, format!("backbone.layers.{l}.mlp.gate_proj.lora_A"), vec![rank, hidden], 0.01);
            add_small(&mut bufs, format!("backbone.layers.{l}.mlp.gate_proj.lora_B"), vec![inter, rank], 0.01);
            add_small(&mut bufs, format!("backbone.layers.{l}.mlp.up_proj.lora_A"), vec![rank, hidden], 0.01);
            add_small(&mut bufs, format!("backbone.layers.{l}.mlp.up_proj.lora_B"), vec![inter, rank], 0.01);
            add_small(&mut bufs, format!("backbone.layers.{l}.mlp.down_proj.lora_A"), vec![rank, inter], 0.01);
            add_small(&mut bufs, format!("backbone.layers.{l}.mlp.down_proj.lora_B"), vec![hidden, rank], 0.01);
        }

        // SpanBilinearHead weights tuned so valid spans score > 0.5 confidence
        add_small(&mut bufs, "span_head.start_proj.weight".into(), vec![proj_dim, hidden], 0.05);
        add_zeros(&mut bufs, "span_head.start_proj.bias".into(), vec![proj_dim]);
        add_small(&mut bufs, "span_head.end_proj.weight".into(), vec![proj_dim, hidden], 0.05);
        add_zeros(&mut bufs, "span_head.end_proj.bias".into(), vec![proj_dim]);
        add_small(&mut bufs, "span_head.start_out.weight".into(), vec![1, proj_dim], 0.05);
        add_zeros(&mut bufs, "span_head.start_out.bias".into(), vec![1]);
        add_small(&mut bufs, "span_head.end_out.weight".into(), vec![1, proj_dim], 0.05);
        add_zeros(&mut bufs, "span_head.end_out.bias".into(), vec![1]);
        add_small(&mut bufs, "span_head.biaffine".into(), vec![proj_dim, proj_dim], 0.1);
        add_small(&mut bufs, "span_head.width_emb.weight".into(), vec![max_span_tokens, 1], 2.5);
        add_small(&mut bufs, "span_head.span_proj.weight".into(), vec![proj_dim, proj_dim], 0.1);
        add_small(&mut bufs, "span_head.label_proj.weight".into(), vec![proj_dim, hidden], 0.1);
        add_zeros(&mut bufs, "span_head.present.weight".into(), vec![1, hidden + 1]);
        add_small(&mut bufs, "span_head.present.bias".into(), vec![1], 2.0);
        bufs.insert("span_head.cal_span_T".into(), (vec![], bytes_of_f32(&[1.0])));

        let views: HashMap<&str, TensorView<'_>> = bufs
            .iter()
            .map(|(k, (sh, b))| (k.as_str(), TensorView::new(StDtype::F32, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(&views, None, &adapters_dir.join(format!("span_{mode}.safetensors"))).unwrap();
    }

    fn write_synthetic_router_adapter(adapters_dir: &std::path::Path) {
        write_synthetic_named_adapter(adapters_dir, "router_lora.safetensors", ".lora_A", ".lora_B", 0.15);
    }

    fn write_synthetic_named_adapter(
        adapters_dir: &std::path::Path,
        filename: &str,
        suffix_a: &str,
        suffix_b: &str,
        val: f32,
    ) {
        std::fs::create_dir_all(adapters_dir).unwrap();
        let hidden = 32usize;
        let inter = 48usize;
        let layers = 4usize;
        let rank = 2usize;

        let mut bufs: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        let add_val = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, name: String, shape: Vec<usize>, v: f32| {
            let n: usize = shape.iter().product();
            m.insert(name, (shape, bytes_of_f32(&vec![v; n])));
        };

        for l in 0..layers {
            for proj in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
            ] {
                add_val(&mut bufs, format!("backbone.layers.{l}.{proj}{suffix_a}"), vec![rank, hidden], val);
                add_val(&mut bufs, format!("backbone.layers.{l}.{proj}{suffix_b}"), vec![hidden, rank], val);
            }
            add_val(&mut bufs, format!("backbone.layers.{l}.mlp.gate_proj{suffix_a}"), vec![rank, hidden], val);
            add_val(&mut bufs, format!("backbone.layers.{l}.mlp.gate_proj{suffix_b}"), vec![inter, rank], val);
            add_val(&mut bufs, format!("backbone.layers.{l}.mlp.up_proj{suffix_a}"), vec![rank, hidden], val);
            add_val(&mut bufs, format!("backbone.layers.{l}.mlp.up_proj{suffix_b}"), vec![inter, rank], val);
            add_val(&mut bufs, format!("backbone.layers.{l}.mlp.down_proj{suffix_a}"), vec![rank, inter], val);
            add_val(&mut bufs, format!("backbone.layers.{l}.mlp.down_proj{suffix_b}"), vec![hidden, rank], val);
        }
        let views: HashMap<&str, TensorView<'_>> = bufs
            .iter()
            .map(|(k, (sh, b))| (k.as_str(), TensorView::new(StDtype::F32, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(&views, None, &adapters_dir.join(filename)).unwrap();
    }

    #[tokio::test]
    async fn test_span_400_disabled_and_422_target_validation() {
        let (_dir, state) = make_test_state(vec![]);
        assert!(!state.engine.capabilities.span);
        let app = build_router(state);

        // 1. capabilities.span == false -> HTTP 400
        let req_400 = serde_json::json!({
            "model": "herb-150m",
            "state": "tok3 tok4",
            "questions": {
                "ents": {
                    "type": "span",
                    "mode": "ner",
                    "instructions": "Extract entities"
                }
            }
        });
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(req_400.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(
            body["detail"],
            "Model 'herb-150m' does not support 'span' questions."
        );

        // 2. Object state without target or non-string target -> HTTP 422
        for bad_span in [
            serde_json::json!({
                "model": "herb-150m",
                "state": { "document": "tok3 tok4" },
                "questions": {
                    "ents": { "type": "span", "mode": "ner", "instructions": "Extract" }
                }
            }),
            serde_json::json!({
                "model": "herb-150m",
                "state": { "document": 12345 },
                "questions": {
                    "ents": { "type": "span", "mode": "ner", "target": "document", "instructions": "Extract" }
                }
            }),
            serde_json::json!({
                "model": "herb-150m",
                "state": { "document": "tok3" },
                "questions": {
                    "ents": { "type": "span", "mode": "ner", "target": "missing_key", "instructions": "Extract" }
                }
            }),
        ] {
            let (st, _) = call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(bad_span.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "expected 422 for {bad_span}");
        }
    }

    #[tokio::test]
    async fn test_span_end_to_end_unicode_utf16_and_mixed_primitives() {
        let dir = make_synthetic_model_dir();
        write_synthetic_span_adapter(&dir.path().join("adapters"), "ner");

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
        assert!(engine.capabilities.span);
        assert_eq!(engine.span_registry.modes(), vec!["ner"]);

        let batcher = DynamicBatcher::spawn(
            engine.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 200,
                queue_capacity: 64,
            },
        );
        let state = Arc::new(AppState {
            engine,
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);

        // /health advertises span: true
        let (st, health_body) = call_json(
            &app,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(health_body["capabilities"]["span"], true);

        // Mixed /v1/systemone: span + noul + choice on raw state with quotes, newline, and non-BMP emoji
        let raw_doc = "🚀 \"tok3\"\ntok4 tok5";
        let payload = serde_json::json!({
            "model": "herb-150m",
            "state": {
                "nested": { "doc": raw_doc }
            },
            "questions": {
                "entities": {
                    "type": "span",
                    "mode": "ner",
                    "target": "nested.doc",
                    "instructions": "Extract tokens",
                    "labels": {
                        "person": "Named person"
                    },
                    "threshold": 0.5,
                    "max_spans": 8
                },
                "is_ok": {
                    "type": "noul",
                    "instructions": "tok6",
                    "criteria": { "true": null, "false": "tok7" }
                },
                "route": {
                    "type": "choice",
                    "instructions": "tok8",
                    "criteria": { "a": null, "b": "tok9" }
                }
            }
        });
        let (st, body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "unexpected response: {body}");
        assert!(body["answers"]["is_ok"]["noul"].is_f64());
        assert_eq!(body["answers"]["route"]["type"], "choice");

        let span_ans = &body["answers"]["entities"];
        assert_eq!(span_ans["type"], "span");
        assert_eq!(span_ans["mode"], "ner");
        assert_eq!(span_ans["target"], "nested.doc");
        let char_len = raw_doc.chars().count();
        assert_eq!(span_ans["target_char_len"], char_len);
        assert!(span_ans["present_prob"].as_f64().unwrap() > 0.5);

        let spans = span_ans["spans"].as_array().unwrap();
        assert!(!spans.is_empty(), "expected at least one decoded span");
        let raw_chars: Vec<char> = raw_doc.chars().collect();
        for sp in spans {
            let s = sp["start"].as_u64().unwrap() as usize;
            let e = sp["end"].as_u64().unwrap() as usize;
            assert!(s < e && e <= char_len);
            let expected_text: String = raw_chars[s..e].iter().collect();
            assert_eq!(sp["text"].as_str().unwrap(), expected_text);
            assert_eq!(sp["label"], "person");
            assert!(sp["label_probabilities"]["person"].is_f64());
            if s >= 1 {
                // Non-BMP '🚀' at index 0 shifts UTF-16 by +1
                assert_eq!(sp["utf16_start"].as_u64().unwrap() as usize, s + 1);
                assert_eq!(sp["utf16_end"].as_u64().unwrap() as usize, e + 1);
            }
        }
    }

    #[tokio::test]
    async fn test_router_adapter_capabilities_validation_isolation_and_zero_base_diff() {
        // 1. Without router_lora.safetensors: capabilities.router == false, adapter: "router" -> 400
        let (_dir_base, state_base) = make_test_state(vec![]);
        assert!(!state_base.engine.capabilities.router);
        assert!(!state_base.engine.text_adapters.contains("router"));
        let app_base = build_router(state_base);

        let (st_health_base, health_base) = call_json(
            &app_base,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_health_base, StatusCode::OK);
        assert_eq!(health_base["capabilities"]["router"], false);

        let base_req = serde_json::json!({
            "model": "herb-150m",
            "state": "tok1 tok2 tok3",
            "questions": {
                "q_noul": {
                    "type": "noul",
                    "instructions": "tok4",
                    "criteria": { "true": null, "false": "tok5" }
                },
                "q_choice": {
                    "type": "choice",
                    "instructions": "tok6",
                    "criteria": { "a": null, "b": "tok7" }
                },
                "q_score": {
                    "type": "score",
                    "instructions": "tok8",
                    "criteria": ["low", "high"]
                }
            }
        });
        let (st_base_ok, body_base_ok) = call_json(
            &app_base,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(base_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_base_ok, StatusCode::OK, "base req failed: {body_base_ok}");

        let bad_router_req = serde_json::json!({
            "model": "herb-150m",
            "adapter": "router",
            "state": "tok1 tok2 tok3",
            "questions": {
                "q": { "type": "noul", "instructions": "tok4" }
            }
        });
        let (st_400, body_400) = call_json(
            &app_base,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(bad_router_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_400, StatusCode::BAD_REQUEST, "expected 400: {body_400}");
        assert!(body_400["detail"].as_str().unwrap().contains("router"));

        // 2. With router_lora.safetensors present in <model_dir>/adapters/: capabilities.router == true
        let dir_router = make_synthetic_model_dir();
        write_synthetic_router_adapter(&dir_router.path().join("adapters"));
        let engine_router = Arc::new(
            HerbEngine::load(
                dir_router.path().to_str().unwrap(),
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
        assert!(engine_router.capabilities.router);
        assert!(!engine_router.capabilities.span);
        assert!(engine_router.text_adapters.contains("router"));

        let batcher_router = DynamicBatcher::spawn(
            engine_router.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 200,
                queue_capacity: 64,
            },
        );
        let state_router = Arc::new(AppState {
            engine: engine_router,
            batcher: batcher_router,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app_router = build_router(state_router);

        let (st_health_router, health_router) = call_json(
            &app_router,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_health_router, StatusCode::OK);
        assert_eq!(health_router["capabilities"]["router"], true);

        // Unknown adapter still returns 400
        let unknown_req = serde_json::json!({
            "model": "herb-150m",
            "state": "tok1 tok2 tok3",
            "questions": {
                "q": { "type": "noul", "instructions": "tok4", "adapter": "nonexistent" }
            }
        });
        let (st_unknown, body_unknown) = call_json(
            &app_router,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(unknown_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_unknown, StatusCode::BAD_REQUEST);
        assert!(body_unknown["detail"].as_str().unwrap().contains("nonexistent"));

        // 3. adapter: None with router_lora loaded is bit-identical (0.00000000 diff) to model without router_lora
        let (st_off, body_off) = call_json(
            &app_router,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(base_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_off, StatusCode::OK);
        assert_eq!(
            body_off["answers"]["q_noul"]["noul"].as_f64().unwrap(),
            body_base_ok["answers"]["q_noul"]["noul"].as_f64().unwrap()
        );
        assert_eq!(
            body_off["answers"]["q_choice"]["probabilities"]["a"].as_f64().unwrap(),
            body_base_ok["answers"]["q_choice"]["probabilities"]["a"].as_f64().unwrap()
        );
        assert_eq!(
            body_off["answers"]["q_score"]["score"].as_f64().unwrap(),
            body_base_ok["answers"]["q_score"]["score"].as_f64().unwrap()
        );

        // 4. Top-level adapter: "router" shifts logits vs adapter: None
        let mut router_req = base_req.clone();
        router_req["adapter"] = serde_json::json!("router");
        let (st_on, body_on) = call_json(
            &app_router,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(router_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_on, StatusCode::OK);
        let p_noul_off = body_off["answers"]["q_noul"]["noul"].as_f64().unwrap();
        let p_noul_on = body_on["answers"]["q_noul"]["noul"].as_f64().unwrap();
        assert!(
            (p_noul_on - p_noul_off).abs() > 1e-6,
            "expected router adapter to shift noul output: off={p_noul_off} on={p_noul_on}"
        );
        let p_choice_off = body_off["answers"]["q_choice"]["probabilities"]["a"].as_f64().unwrap();
        let p_choice_on = body_on["answers"]["q_choice"]["probabilities"]["a"].as_f64().unwrap();
        assert!(
            (p_choice_on - p_choice_off).abs() > 1e-6,
            "expected router adapter to shift choice output: off={p_choice_off} on={p_choice_on}"
        );

        // 5. Mixed single-request batch (adapter: None + per-question adapter: "router") stays isolated
        let mixed_req = serde_json::json!({
            "model": "herb-150m",
            "state": "tok1 tok2 tok3",
            "questions": {
                "q_noul_off": {
                    "type": "noul",
                    "instructions": "tok4",
                    "criteria": { "true": null, "false": "tok5" }
                },
                "q_noul_on": {
                    "type": "noul",
                    "adapter": "router",
                    "instructions": "tok4",
                    "criteria": { "true": null, "false": "tok5" }
                },
                "q_choice_off": {
                    "type": "choice",
                    "instructions": "tok6",
                    "criteria": { "a": null, "b": "tok7" }
                },
                "q_choice_on": {
                    "type": "choice",
                    "adapter": "router",
                    "instructions": "tok6",
                    "criteria": { "a": null, "b": "tok7" }
                }
            }
        });
        let (st_mix, body_mix) = call_json(
            &app_router,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(mixed_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_mix, StatusCode::OK);
        assert_eq!(body_mix["answers"]["q_noul_off"]["noul"].as_f64().unwrap(), p_noul_off);
        assert_eq!(body_mix["answers"]["q_noul_on"]["noul"].as_f64().unwrap(), p_noul_on);
        assert_eq!(
            body_mix["answers"]["q_choice_off"]["probabilities"]["a"].as_f64().unwrap(),
            p_choice_off
        );
        assert_eq!(
            body_mix["answers"]["q_choice_on"]["probabilities"]["a"].as_f64().unwrap(),
            p_choice_on
        );

        // 6. Concurrent requests (adapter: None vs adapter: "router") coalesced through batcher stay isolated
        let (res_off, res_on) = tokio::join!(
            call_json(
                &app_router,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(base_req.to_string()))
                    .unwrap(),
            ),
            call_json(
                &app_router,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(router_req.to_string()))
                    .unwrap(),
            )
        );
        assert_eq!(res_off.0, StatusCode::OK);
        assert_eq!(res_on.0, StatusCode::OK);
        assert_eq!(res_off.1["answers"]["q_noul"]["noul"].as_f64().unwrap(), p_noul_off);
        assert_eq!(res_on.1["answers"]["q_noul"]["noul"].as_f64().unwrap(), p_noul_on);
    }

    #[tokio::test]
    async fn test_guardrail_tool_and_audio_decision_adapter_isolation_and_zero_base_diff() {
        let (_dir_base, state_base) = make_test_state(vec![]);
        assert!(!state_base.engine.capabilities.guardrail_tool);
        let app_base = build_router(state_base);

        let base_req = serde_json::json!({
            "model": "herb-150m",
            "state": "tok1 tok2 tok3",
            "questions": {
                "q_noul": { "type": "noul", "instructions": "tok4" }
            }
        });
        let (st_base, body_base) = call_json(
            &app_base,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(base_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_base, StatusCode::OK);

        // Load both router_lora + guardrail_tool_lora into <model_dir>/adapters/
        let dir = make_synthetic_model_dir();
        write_synthetic_named_adapter(&dir.path().join("adapters"), "router_lora.safetensors", ".lora_A", ".lora_B", 0.15);
        write_synthetic_named_adapter(&dir.path().join("adapters"), "guardrail_tool_lora.safetensors", ".lora_A", ".lora_B", 0.22);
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
        assert!(engine.capabilities.router);
        assert!(engine.capabilities.guardrail_tool);
        assert!(engine.text_adapters.contains("guardrail_tool"));
        assert!(!engine.audio_lora_loaded);

        let batcher = DynamicBatcher::spawn(
            engine.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 0,
                queue_capacity: 64,
            },
        );
        let state = Arc::new(AppState {
            engine,
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 2048,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: None,
            on_overflow: OverflowPolicy::Error,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);

        let (st_h, health) = call_json(&app, Request::builder().uri("/health").body(Body::empty()).unwrap()).await;
        assert_eq!(st_h, StatusCode::OK);
        assert_eq!(health["capabilities"]["guardrail_tool"], true);

        // Off-adapter (None) must have exact 0.000000 diff vs base
        let (st_off, body_off) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(base_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_off, StatusCode::OK);
        assert_eq!(
            body_off["answers"]["q_noul"]["noul"].as_f64().unwrap(),
            body_base["answers"]["q_noul"]["noul"].as_f64().unwrap()
        );

        // adapter: "guardrail_tool" must shift output and differ from adapter: "router"
        let mut g_req = base_req.clone();
        g_req["adapter"] = serde_json::json!("guardrail_tool");
        let mut r_req = base_req.clone();
        r_req["adapter"] = serde_json::json!("router");
        let (res_g, res_r) = tokio::join!(
            call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(g_req.to_string()))
                    .unwrap(),
            ),
            call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(r_req.to_string()))
                    .unwrap(),
            )
        );
        assert_eq!(res_g.0, StatusCode::OK);
        assert_eq!(res_r.0, StatusCode::OK);
        let p_g = res_g.1["answers"]["q_noul"]["noul"].as_f64().unwrap();
        let p_r = res_r.1["answers"]["q_noul"]["noul"].as_f64().unwrap();
        let p_off = body_off["answers"]["q_noul"]["noul"].as_f64().unwrap();
        assert!((p_g - p_off).abs() > 1e-6);
        assert!((p_g - p_r).abs() > 1e-6);

        // Verify audio_decision_lora.safetensors (.audio_lora_A/.audio_lora_B normalization + 0.0 text/vision drift)
        write_synthetic_named_adapter(
            &dir.path().join("adapters"),
            "audio_decision_lora.safetensors",
            ".audio_lora_A",
            ".audio_lora_B",
            0.18,
        );
        let raw_audio = candle_core::safetensors::load(
            dir.path().join("adapters").join("audio_decision_lora.safetensors"),
            &Device::Cpu,
        )
        .unwrap();
        let norm_audio: HashMap<String, candle_core::Tensor> = raw_audio
            .into_iter()
            .map(|(k, v)| {
                (
                    k.replace(".audio_lora_A", ".lora_A")
                        .replace(".audio_lora_B", ".lora_B"),
                    v,
                )
            })
            .collect();
        let audio_w = crate::model::span_head::SpanAdapterWeights::from_tensors(
            "audio_decision",
            norm_audio,
            &crate::model::span_head::SpanHeadConfig::default(),
            None,
            &Device::Cpu,
            DType::F32,
        )
        .unwrap();
        assert_eq!(audio_w.lora_layers.len(), 28);
        let pair = audio_w.lora_layers.get("backbone.layers.0.self_attn.q_proj").unwrap().clone();
        let base_w = candle_core::Tensor::randn(0.0f32, 0.1, (32, 32), &Device::Cpu).unwrap();
        let mut tll = crate::model::span_head::TaskLoRALinear::new(candle_nn::Linear::new(base_w.clone(), None));
        tll.insert_adapter("audio_decision", pair);
        let x = candle_core::Tensor::randn(0.0f32, 1.0, (3, 32), &Device::Cpu).unwrap();
        let y_base = tll.forward(&x, None).unwrap();
        let y_aud = tll.forward(&x, Some("audio_decision")).unwrap();
        let base_expected = x.matmul(&base_w.t().unwrap()).unwrap();
        let diff_none = (&y_base - &base_expected).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        let diff_aud = (&y_aud - &y_base).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert_eq!(diff_none, 0.0);
        assert!(diff_aud > 1e-4);
    }

    #[tokio::test]
    async fn test_omni_v3_early_inline_load_and_box_v3_prediction() {
        let dir = make_synthetic_omni_dir();
        let p = dir.path();

        // 1. Invalid EarlyInline config with has_vision_fusion=true must fail closed
        let mut bad_cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(p.join("config.json")).unwrap()).unwrap();
        bad_cfg["fusion_mode"] = serde_json::json!("early_inline");
        std::fs::write(p.join("config.json"), serde_json::to_string_pretty(&bad_cfg).unwrap()).unwrap();
        assert!(
            HerbEngine::load(p.to_str().unwrap(), Device::Cpu, DType::F32, Some(256), None, None, None, None, false).is_err(),
            "EarlyInline with has_vision_fusion=true must fail validation"
        );

        // 2. Valid EarlyInline config + standalone adapters/box_head.safetensors + adapters/box_lora.safetensors
        let mut v3_cfg = bad_cfg;
        v3_cfg["has_vision_fusion"] = serde_json::json!(false);
        v3_cfg["has_audio_fusion"] = serde_json::json!(false);
        v3_cfg["box_head_version"] = serde_json::json!(3);
        std::fs::write(p.join("config.json"), serde_json::to_string_pretty(&v3_cfg).unwrap()).unwrap();

        let vis_dim = 32usize;
        let text_dim = 32usize;
        let box_d = 16usize;
        let mut bh_bufs: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        let add_f = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, k: String, sh: Vec<usize>, v: f32| {
            let n: usize = sh.iter().product();
            m.insert(k, (sh, bytes_of_f32(&vec![v; n])));
        };
        let add_ln = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, pfx: &str, d: usize| {
            add_f(m, format!("{pfx}.weight"), vec![d], 1.0);
            add_f(m, format!("{pfx}.bias"), vec![d], 0.0);
        };
        let add_lin = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, pfx: &str, o: usize, i: usize, bias: bool| {
            add_f(m, format!("{pfx}.weight"), vec![o, i], 0.02);
            if bias {
                add_f(m, format!("{pfx}.bias"), vec![o], 0.0);
            }
        };
        let add_sep = |m: &mut HashMap<String, (Vec<usize>, Vec<u8>)>, pfx: &str, d: usize| {
            add_f(m, format!("{pfx}.dw.weight"), vec![d, 1, 3, 3], 0.05);
            add_f(m, format!("{pfx}.dw.bias"), vec![d], 0.0);
            add_ln(m, &format!("{pfx}.gn"), d);
            add_f(m, format!("{pfx}.pw1.weight"), vec![d * 2, d, 1, 1], 0.02);
            add_f(m, format!("{pfx}.pw1.bias"), vec![d * 2], 0.0);
            add_f(m, format!("{pfx}.pw2.weight"), vec![d, d * 2, 1, 1], 0.02);
            add_f(m, format!("{pfx}.pw2.bias"), vec![d], 0.0);
        };
        add_ln(&mut bh_bufs, "ctx_proj.0", text_dim);
        add_lin(&mut bh_bufs, "ctx_proj.1", box_d, text_dim, true);
        add_lin(&mut bh_bufs, "coarse_coord_proj.0", box_d, 4, true);
        add_lin(&mut bh_bufs, "coarse_coord_proj.2", box_d, box_d, true);
        add_sep(&mut bh_bufs, "coarse_conv", box_d);
        add_ln(&mut bh_bufs, "vis_proj.0", vis_dim);
        add_lin(&mut bh_bufs, "vis_proj.1", box_d, vis_dim, true);
        add_lin(&mut bh_bufs, "vis_raw_proj", box_d, vis_dim, false);
        add_lin(&mut bh_bufs, "mag_proj", box_d, 1, true);
        add_lin(&mut bh_bufs, "hi_coord_proj.0", box_d, 4, true);
        add_lin(&mut bh_bufs, "hi_coord_proj.2", box_d, box_d, true);
        add_f(&mut bh_bufs, "fpn_fuse.0.weight".into(), vec![box_d, box_d * 2, 1, 1], 0.02);
        add_f(&mut bh_bufs, "fpn_fuse.0.bias".into(), vec![box_d], 0.0);
        add_ln(&mut bh_bufs, "fpn_fuse.1", box_d);
        add_sep(&mut bh_bufs, "fpn_conv1", box_d);
        add_sep(&mut bh_bufs, "fpn_conv2", box_d);
        let mask_mid = (box_d / 2).max(16);
        add_f(&mut bh_bufs, "mask_head.0.weight".into(), vec![mask_mid, box_d, 3, 3], 0.02);
        add_f(&mut bh_bufs, "mask_head.0.bias".into(), vec![mask_mid], 0.0);
        add_ln(&mut bh_bufs, "mask_head.1", mask_mid);
        add_f(&mut bh_bufs, "mask_head.3.weight".into(), vec![1, mask_mid, 1, 1], 0.02);
        add_f(&mut bh_bufs, "mask_head.3.bias".into(), vec![1], 0.0);
        let edge_in = box_d * 3 + 2;
        add_ln(&mut bh_bufs, "y_head.0", edge_in);
        add_lin(&mut bh_bufs, "y_head.1", box_d, edge_in, true);
        add_lin(&mut bh_bufs, "y_head.3", 4, box_d, true);
        add_ln(&mut bh_bufs, "x_head.0", edge_in);
        add_lin(&mut bh_bufs, "x_head.1", box_d, edge_in, true);
        add_lin(&mut bh_bufs, "x_head.3", 4, box_d, true);
        add_f(&mut bh_bufs, "mask_to_y_edges.weight".into(), vec![2, 2, 5], 0.1);
        add_f(&mut bh_bufs, "mask_to_y_edges.bias".into(), vec![2], 0.0);
        add_f(&mut bh_bufs, "mask_to_x_edges.weight".into(), vec![2, 2, 5], 0.1);
        add_f(&mut bh_bufs, "mask_to_x_edges.bias".into(), vec![2], 0.0);
        add_ln(&mut bh_bufs, "summary_proj.0", text_dim);
        add_lin(&mut bh_bufs, "summary_proj.1", box_d, text_dim, true);
        add_ln(&mut bh_bufs, "conf_head.0", box_d * 2 + 10);
        add_lin(&mut bh_bufs, "conf_head.1", box_d, box_d * 2 + 10, true);
        add_lin(&mut bh_bufs, "conf_head.3", 1, box_d, true);

        let adapters_dir = p.join("adapters");
        std::fs::create_dir_all(&adapters_dir).unwrap();
        let bh_views: HashMap<&str, TensorView<'_>> = bh_bufs
            .iter()
            .map(|(k, (sh, b))| (k.as_str(), TensorView::new(StDtype::F32, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(&bh_views, None, &adapters_dir.join("box_head.safetensors")).unwrap();
        write_synthetic_named_adapter(&adapters_dir, "box_lora.safetensors", ".box_lora_A", ".box_lora_B", 0.12);
        write_synthetic_named_adapter(&adapters_dir, "vision_lora.safetensors", ".lora_A", ".lora_B", 0.08);

        let mut tok_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(p.join("tokenizer.json")).unwrap(),
        )
        .unwrap();
        let vocab_obj = tok_json["model"]["vocab"].as_object_mut().unwrap();
        vocab_obj.insert("scene".into(), serde_json::json!(50));
        vocab_obj.insert("exemplar".into(), serde_json::json!(51));
        vocab_obj.insert("<".into(), serde_json::json!(52));
        vocab_obj.insert(">".into(), serde_json::json!(53));
        std::fs::write(p.join("tokenizer.json"), tok_json.to_string()).unwrap();

        let engine = Arc::new(
            HerbEngine::load(p.to_str().unwrap(), Device::Cpu, DType::F32, Some(256), None, None, None, None, false)
                .unwrap(),
        );
        assert_eq!(engine.fusion_mode, crate::model::omni_v3::FusionMode::EarlyInline);
        assert!(engine.vision_fusion.is_none());
        assert!(engine.audio_fusion.is_none());
        assert!(engine.box_head.is_none());
        assert!(engine.box_head_v3.is_some());
        assert!(engine.vision_lora_loaded);
        assert!(engine.box_lora_loaded);
        assert!(engine.capabilities.box_head);

        // Text-only pass with vision_lora + box_lora loaded must have exact 0.0 drift vs base
        let txt_ids = vec![1u32, 2, 3, 4];
        let bb = engine.ultrabert().unwrap();
        let h_none = bb.forward_last_hidden_with_adapter(&[txt_ids.as_slice()], None, 0, None).unwrap();
        let h_vis = bb.forward_last_hidden_with_adapter(&[txt_ids.as_slice()], None, 0, Some("vision")).unwrap();
        let h_box = bb.forward_last_hidden_with_adapter(&[txt_ids.as_slice()], None, 0, Some("box")).unwrap();
        let h_vbox = bb.forward_last_hidden_with_adapter(&[txt_ids.as_slice()], None, 0, Some("vision_box")).unwrap();
        let diff_vis = (&h_vis[0] - &h_none[0]).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        let diff_box = (&h_box[0] - &h_none[0]).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        let diff_vbox = (&h_vbox[0] - &h_none[0]).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff_vis > 1e-4 && diff_box > 1e-4 && diff_vbox > 1e-4);

        let img = crate::media::PreprocessedImage {
            patches: vec![0.1f32; 16 * 48],
            hp: 4,
            wp: 4,
            orig_h: 16,
            orig_w: 16,
        };
        let pred = engine
            .predict_box_preprocessed(
                &serde_json::json!({"scene": "shelf"}),
                &serde_json::json!("red mug"),
                &img,
                false,
            )
            .unwrap();
        assert!(0.0 <= pred.top && pred.top <= pred.bottom && pred.bottom <= 1.0);
        assert!(0.0 <= pred.left && pred.left <= pred.right && pred.right <= 1.0);
        assert!(pred.confidence.is_finite() && (0.0..=1.0).contains(&pred.confidence));

        // 3. Multi-image HTTP POST /v1/systemone (`scene` + `exemplar`) encodes BOTH images
        // (`vis_grids.len() == 2`) so SpatialBoxHeadV3 cross_ref + adaptive peak window fire.
        let batcher = DynamicBatcher::spawn(
            engine.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 0,
                queue_capacity: 64,
            },
        );
        let state = Arc::new(AppState {
            engine: engine.clone(),
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 2048,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: None,
            on_overflow: OverflowPolicy::Error,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);

        use base64::Engine as _;
        let scene_b64 = base64::engine::general_purpose::STANDARD.encode(make_tiny_png(200, 30, 30));
        let ex_b64 = base64::engine::general_purpose::STANDARD.encode(make_tiny_png(20, 40, 220));
        let multi_box_req = serde_json::json!({
            "model": "herb-150m",
            "state": "<scene> <exemplar>",
            "assets": {
                "scene": { "type": "image", "data_base64": scene_b64 },
                "exemplar": { "type": "image", "data_base64": ex_b64 }
            },
            "questions": {
                "q_box": { "type": "box", "instructions": "find exemplar in scene" }
            }
        });
        let (st_box, body_box) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("TypeSafe-Danger-Zone-Images", "true")
                .body(Body::from(multi_box_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_box, StatusCode::OK, "multi-image box failed: {body_box}");
        let ans = &body_box["answers"]["q_box"];
        assert!(ans["box"]["top"].as_f64().unwrap().is_finite(), "ans={ans}");
        assert!(ans["confidence"].as_f64().unwrap().is_finite(), "ans={ans}");

        // Verify encode_preprocessed_media_batch produces vis_grids.len() == 2 for scene + exemplar
        let ex_img = crate::media::PreprocessedImage {
            patches: vec![0.2f32; 16 * 48],
            hp: 4,
            wp: 4,
            orig_h: 16,
            orig_w: 16,
        };
        let multi_ctx = engine
            .encode_preprocessed_media(&[img, ex_img], &[])
            .unwrap()
            .unwrap();
        assert_eq!(multi_ctx.vis_grids.as_ref().unwrap().len(), 2);

        // Verify EarlyInline placeholder splicing token offsets & vis_span extraction
        let inline_state = serde_json::json!("SCENE: <scene>");
        let inline_q = serde_json::json!("Where is <exemplar> located in <scene>?");
        let st_ids = engine.tokenizer.encode_state(&inline_state, true).unwrap();
        let q_ids = engine.tokenizer.encode_text(inline_q.as_str().unwrap()).unwrap();
        let mut raw_ids: Vec<u32> = Vec::new();
        if let Some(bos) = engine.tokenizer.bos_id {
            raw_ids.push(bos);
        }
        raw_ids.extend_from_slice(&st_ids);
        if let Some(sep) = engine.tokenizer.sep_id {
            raw_ids.push(sep);
        }
        raw_ids.extend_from_slice(&q_ids);
        if let Some(sep) = engine.tokenizer.sep_id {
            raw_ids.push(sep);
        }
        let ph_keys = vec!["scene".to_string(), "exemplar".to_string()];
        let phs = crate::model::find_placeholder_token_spans(&engine.tokenizer, &raw_ids, &ph_keys)
            .unwrap();
        assert_eq!(
            phs.len(),
            2,
            "expected both <scene> and <exemplar> placeholders; phs={phs:?} raw_ids={raw_ids:?} st_ids={st_ids:?} q_ids={q_ids:?}"
        );
        assert_eq!(phs[0].key, "scene");
        assert_eq!(phs[1].key, "exemplar");
        assert!(phs[0].end <= phs[1].start);
        let ph_removed: usize = phs.iter().map(|p| p.end - p.start).sum();
        let expected_inline_tokens = raw_ids.len() - ph_removed + multi_ctx.prefix_len;

        let inline_preds = engine
            .predict_box_batch_with_media_keys(
                &inline_state,
                &[inline_q],
                &[multi_ctx],
                Some(&[ph_keys]),
                true,
            )
            .unwrap();
        assert_eq!(inline_preds.len(), 1);
        assert_eq!(inline_preds[0].input_tokens, expected_inline_tokens);
        assert!(inline_preds[0].top.is_finite() && inline_preds[0].confidence.is_finite());
    }

    #[tokio::test]
    async fn test_systemone_truncation_diagnostic_headers() {
        let (_dir, state) = make_test_state(vec![]);
        let app = build_router(state);

        // 1. Short state fits within max_seq_len=256 -> X-Herb-Truncated: false
        let short_req = serde_json::json!({
            "model": "herb-150m",
            "state": { "status": "paid" },
            "questions": {
                "q1": { "type": "noul", "instructions": "Is it paid?" }
            }
        });
        let resp_short = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(short_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_short.status(), StatusCode::OK);
        assert_eq!(
            resp_short.headers().get("x-herb-truncated").unwrap(),
            "false"
        );
        assert_eq!(
            resp_short.headers().get("x-herb-max-seq-len").unwrap(),
            "256"
        );
        assert_eq!(
            resp_short
                .headers()
                .get("x-herb-dropped-state-tokens")
                .unwrap(),
            "0"
        );

        // 2. Oversized state exceeds max_seq_len=256 -> X-Herb-Truncated: true, dropped > 0
        let long_text = (0..300)
            .map(|i| format!("tok{}", 3 + (i % 50)))
            .collect::<Vec<_>>()
            .join(" ");
        let long_req = serde_json::json!({
            "model": "herb-150m",
            "state": long_text,
            "questions": {
                "q1": { "type": "noul", "instructions": "Is it paid?" }
            }
        });
        let resp_long = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(long_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_long.status(), StatusCode::OK);
        assert_eq!(
            resp_long.headers().get("x-herb-truncated").unwrap(),
            "true"
        );
        assert_eq!(
            resp_long.headers().get("x-herb-max-seq-len").unwrap(),
            "256"
        );
        let dropped: usize = resp_long
            .headers()
            .get("x-herb-dropped-state-tokens")
            .unwrap()
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(dropped > 0, "expected dropped_state_tokens > 0, got {dropped}");
    }

    #[tokio::test]
    async fn test_health_exposes_prefix_kv_flag_default_false() {
        let (_dir, base_state) = make_test_state(vec![]);
        assert!(!base_state.accel.prefix_kv);
        let app_off = build_router(base_state.clone());
        let (st, health_off) = call_json(
            &app_off,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(health_off["prefix_kv"], false);
        assert_eq!(health_off["prefix_kv_supported"], false);

        let state_on = Arc::new(AppState {
            engine: base_state.engine.clone(),
            batcher: base_state.batcher.clone(),
            default_orders: base_state.default_orders,
            orders_margin: base_state.orders_margin,
            orders_inline_max_tokens: base_state.orders_inline_max_tokens,
            max_seq_len: base_state.max_seq_len,
            standard_max_seq_len: base_state.standard_max_seq_len,
            long_context_max_seq_len: base_state.long_context_max_seq_len,
            on_overflow: base_state.on_overflow,
            api_keys: base_state.api_keys.clone(),
            device_label: base_state.device_label.clone(),
            accel: crate::config::AccelConfig {
                prefix_kv: true,
                ..Default::default()
            },
        });
        let app_on = build_router(state_on);
        let (st2, health_on) = call_json(
            &app_on,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st2, StatusCode::OK);
        assert_eq!(health_on["prefix_kv"], true);
        assert_eq!(health_on["prefix_kv_supported"], false);
    }

    #[tokio::test]
    async fn test_eg2_omni_health_r5_span_adapter_400_r4_grouping_noul_r1_and_box() {
        use base64::Engine as _;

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
        assert!(engine.is_eg2());
        assert!(!engine.supports_prefix_kv());

        let batcher = DynamicBatcher::spawn(
            engine.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 200,
                queue_capacity: 64,
            },
        );
        let state = Arc::new(AppState {
            engine,
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);

        // 1. /health enforces R5 & HER-28 feature flags and full AV+Box capabilities
        let (st, health) = call_json(
            &app,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(health["status"], "ok");
        assert_eq!(health["backend"], "rust-candle");
        assert_eq!(health["prefix_kv"], false);
        assert_eq!(health["prefix_kv_supported"], false);
        assert_eq!(health["capabilities"]["vision"], true);
        assert_eq!(health["capabilities"]["audio"], true);
        assert_eq!(health["capabilities"]["box"], true);
        assert_eq!(health["capabilities"]["span"], false);
        assert_eq!(health["capabilities"]["router"], false);
        assert_eq!(health["capabilities"]["guardrail_tool"], false);

        // 2. /v1/models advertises the loaded omni catalog
        let (st, models_resp) = call_json(
            &app,
            Request::builder().uri("/v1/models").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let models = models_resp["models"].as_array().unwrap();
        assert!(!models.is_empty());

        // 3. Clean HTTP 400 rejections for unimplemented span + router/guardrail_tool adapters
        for (label, bad_req) in [
            (
                "span",
                serde_json::json!({
                    "model": "herb-omni",
                    "state": "State tok0 tok1",
                    "questions": {
                        "q_span": { "type": "span", "mode": "ner", "instructions": "Extract entities" }
                    }
                }),
            ),
            (
                "router",
                serde_json::json!({
                    "model": "herb-omni",
                    "adapter": "router",
                    "state": "State tok0 tok1",
                    "questions": {
                        "q_noul": { "type": "noul", "instructions": "Healthy?" }
                    }
                }),
            ),
            (
                "guardrail_tool",
                serde_json::json!({
                    "model": "herb-omni",
                    "adapter": "guardrail_tool",
                    "state": "State tok0 tok1",
                    "questions": {
                        "q_noul": { "type": "noul", "instructions": "Healthy?" }
                    }
                }),
            ),
        ] {
            let (err_st, err_body) = call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(bad_req.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(
                err_st, StatusCode::BAD_REQUEST,
                "expected 400 for unsupported feature {label}, got {err_body}"
            );
        }

        // 4. Text E2E: R1 noul polarity invariance, choice, score, usage (no output_tokens), Cache-Control & Server-Timing
        let text_req = serde_json::json!({
            "model": "herb-omni",
            "state": "State tok0 tok1 tok2",
            "questions": {
                "noul_tf": {
                    "type": "noul",
                    "instructions": "Healthy?",
                    "criteria": { "true": "Passed", "false": "Failed" }
                },
                "noul_ft": {
                    "type": "noul",
                    "instructions": "Healthy?",
                    "criteria": { "false": "Failed", "true": "Passed" }
                },
                "mood": {
                    "type": "choice",
                    "instructions": "Check",
                    "criteria": { "angry": "no", "calm": "yes" }
                },
                "lvl": {
                    "type": "score",
                    "criteria": ["low", "high"]
                }
            }
        });
        let text_http = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(text_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        if text_http.status() != StatusCode::OK {
            let err_status = text_http.status();
            let err_b = text_http.into_body().collect().await.unwrap().to_bytes();
            panic!(
                "text_req failed status={err_status}: {}",
                String::from_utf8_lossy(&err_b)
            );
        }
        let cache_ctl = text_http
            .headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok())
            .expect("missing Cache-Control");
        assert!(cache_ctl.contains("no-store"), "Cache-Control={cache_ctl}");
        let srv_timing = text_http
            .headers()
            .get("server-timing")
            .and_then(|v| v.to_str().ok())
            .expect("missing Server-Timing");
        assert!(srv_timing.contains("infer;dur="), "Server-Timing={srv_timing}");
        assert!(srv_timing.contains("total;dur="), "Server-Timing={srv_timing}");
        let text_bytes = text_http.into_body().collect().await.unwrap().to_bytes();
        let text_body: Value = serde_json::from_slice(&text_bytes).unwrap();
        assert!(
            text_body["usage"]["input_tokens"].as_u64().unwrap_or(0) > 0,
            "missing usage.input_tokens in {text_body}"
        );
        assert!(
            text_body["usage"].get("output_tokens").is_none(),
            "unexpected output_tokens in {text_body}"
        );
        let p_tf = text_body["answers"]["noul_tf"]["noul"].as_f64().unwrap();
        let p_ft = text_body["answers"]["noul_ft"]["noul"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&p_tf));
        assert!(
            (p_tf - p_ft).abs() < 1e-6,
            "R1 noul criteria order broke invariance: p_tf={p_tf} vs p_ft={p_ft}"
        );
        assert_eq!(text_body["answers"]["noul_tf"]["type"], "noul");
        assert_eq!(text_body["answers"]["noul_tf"].as_object().unwrap().len(), 2);
        let mood_probs = text_body["answers"]["mood"]["probabilities"].as_object().unwrap();
        let mood_sum = mood_probs["angry"].as_f64().unwrap() + mood_probs["calm"].as_f64().unwrap();
        assert!((mood_sum - 1.0).abs() < 1e-5);
        let lvl_probs = text_body["answers"]["lvl"]["probabilities"].as_object().unwrap();
        assert_eq!(lvl_probs.len(), 2);
        let lvl_sum: f64 = lvl_probs.values().map(|v| v.as_f64().unwrap()).sum();
        assert!((lvl_sum - 1.0).abs() < 1e-5);

        // 5. Multimodal E2E: R4 heterogeneous grouping (AV + image-only + audio-only + box) + concurrent text vs AV
        let mut img24 = image::RgbImage::new(24, 24);
        for (x, y, px) in img24.enumerate_pixels_mut() {
            *px = image::Rgb([((x * 9) % 255) as u8, ((y * 9) % 255) as u8, 80]);
        }
        let mut png24 = Vec::new();
        image::DynamicImage::ImageRgb8(img24)
            .write_to(&mut std::io::Cursor::new(&mut png24), image::ImageFormat::Png)
            .unwrap();
        let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png24);
        let wav_b64 = base64::engine::general_purpose::STANDARD.encode(make_tiny_wav());

        let mm_req = serde_json::json!({
            "model": "herb-omni",
            "state": { "scene": "img0", "clip": "aud0", "note": "Check" },
            "assets": {
                "img0": { "type": "image", "format": "png", "data_base64": png_b64 },
                "aud0": { "type": "audio", "format": "wav", "data_base64": wav_b64 }
            },
            "questions": {
                "q_av": { "type": "noul", "instructions": "Healthy?" },
                "q_vis": { "type": "noul", "instructions": "Healthy `scene`?" },
                "q_aud": { "type": "noul", "instructions": "Audio `clip`?" },
                "q_box": { "type": "box", "instructions": "Locate `scene`" }
            }
        });
        let pure_text_req = serde_json::json!({
            "model": "herb-omni",
            "state": "State tok3 tok4 tok5",
            "questions": {
                "q_txt": { "type": "noul", "instructions": "Healthy?" }
            }
        });

        let ((st_mm, mm_body), (st_txt, txt_body)) = tokio::join!(
            call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(mm_req.to_string()))
                    .unwrap(),
            ),
            call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(pure_text_req.to_string()))
                    .unwrap(),
            )
        );
        assert_eq!(st_mm, StatusCode::OK, "EG2 multimodal R4 request failed: {mm_body}");
        assert_eq!(st_txt, StatusCode::OK, "EG2 concurrent text request failed: {txt_body}");
        for qk in ["q_av", "q_vis", "q_aud"] {
            assert_eq!(mm_body["answers"][qk]["type"], "noul");
            let p = mm_body["answers"][qk]["noul"].as_f64().unwrap();
            assert!((0.0..=1.0).contains(&p));
        }
        let box_ans = &mm_body["answers"]["q_box"];
        assert_eq!(box_ans["type"], "box");
        assert_eq!(box_ans.as_object().unwrap().len(), 3);
        let b = &box_ans["box"];
        assert!(b["top"].as_f64().unwrap().is_finite());
        assert!(b["left"].as_f64().unwrap().is_finite());
        assert!(b["bottom"].as_f64().unwrap().is_finite());
        assert!(b["right"].as_f64().unwrap().is_finite());
        assert!(box_ans["confidence"].as_f64().unwrap().is_finite());
    }

    #[test]
    fn test_try_prepare_prefix_kv_batch_planning_and_guards() {
        let (_dir, state) = make_test_state(vec![]);
        let req_json = serde_json::json!({
            "model": "herb-150m",
            "adapter": "ad_shared",
            "state": {"msg": "tok3 tok4 tok5 tok6 tok7 tok8"},
            "questions": {
                "q1": { "type": "noul", "instructions": "Is it urgent?" },
                "q2": {
                    "type": "choice",
                    "instructions": "Category?",
                    "criteria": {"a": "alpha", "b": "beta"}
                },
                "q3": {
                    "type": "score",
                    "instructions": "Rate it",
                    "criteria": ["low", "high"]
                }
            }
        });
        let validated = validate_systemone_request(&req_json, true).unwrap();
        let other_qids = vec!["q1".to_string(), "q2".to_string(), "q3".to_string()];
        let mut grouped = IndexMap::new();
        grouped.insert((Vec::new(), Vec::new()), other_qids.clone());
        let raw_state_ids = state
            .engine
            .tokenizer
            .encode_state(&validated.state, true)
            .unwrap();
        let norm_id = |v: &Value| v.clone();

        // Off flag / empty state / extra media / multimodal group -> Ok(None)
        assert!(try_prepare_prefix_kv_batch(
            &state.engine,
            false,
            &raw_state_ids,
            &grouped,
            false,
            &validated,
            &other_qids,
            2,
            128,
            OverflowPolicy::Truncate,
            0.0,
            512,
            &norm_id,
        )
        .unwrap()
        .is_none());

        assert!(try_prepare_prefix_kv_batch(
            &state.engine,
            true,
            &[],
            &grouped,
            false,
            &validated,
            &other_qids,
            2,
            128,
            OverflowPolicy::Truncate,
            0.0,
            512,
            &norm_id,
        )
        .unwrap()
        .is_none());

        assert!(try_prepare_prefix_kv_batch(
            &state.engine,
            true,
            &raw_state_ids,
            &grouped,
            true,
            &validated,
            &other_qids,
            2,
            128,
            OverflowPolicy::Truncate,
            0.0,
            512,
            &norm_id,
        )
        .unwrap()
        .is_none());

        let mut img_grouped = IndexMap::new();
        img_grouped.insert((vec!["img_0".to_string()], Vec::new()), other_qids.clone());
        assert!(try_prepare_prefix_kv_batch(
            &state.engine,
            true,
            &raw_state_ids,
            &img_grouped,
            false,
            &validated,
            &other_qids,
            2,
            128,
            OverflowPolicy::Truncate,
            0.0,
            512,
            &norm_id,
        )
        .unwrap()
        .is_none());

        // Mixed per-question adapters -> fallback Ok(None)
        let mixed_json = serde_json::json!({
            "model": "herb-150m",
            "state": "tok3 tok4",
            "questions": {
                "q1": { "type": "noul", "instructions": "Q1?", "adapter": "ad_a" },
                "q2": { "type": "noul", "instructions": "Q2?" }
            }
        });
        let mixed_val = validate_systemone_request(&mixed_json, true).unwrap();
        let mut mixed_grouped = IndexMap::new();
        mixed_grouped.insert(
            (Vec::new(), Vec::new()),
            vec!["q1".to_string(), "q2".to_string()],
        );
        assert!(try_prepare_prefix_kv_batch(
            &state.engine,
            true,
            &raw_state_ids,
            &mixed_grouped,
            false,
            &mixed_val,
            &["q1".to_string(), "q2".to_string()],
            1,
            128,
            OverflowPolicy::Truncate,
            0.0,
            512,
            &norm_id,
        )
        .unwrap()
        .is_none());

        // Valid homogeneous multi-question batch matches full sequence assembly
        let plan = try_prepare_prefix_kv_batch(
            &state.engine,
            true,
            &raw_state_ids,
            &grouped,
            false,
            &validated,
            &other_qids,
            2,
            128,
            OverflowPolicy::Truncate,
            0.0,
            512,
            &norm_id,
        )
        .unwrap()
        .expect("expected active prefix KV plan");
        assert_eq!(plan.adapter.as_deref(), Some("ad_shared"));
        assert_eq!(
            plan.prefix_ids.first().copied(),
            state.engine.tokenizer.bos_id
        );
        let (full_q2_meta, full_q2_passes) = prepare_parsed_question_passes(
            &state.engine,
            &validated.questions["q2"],
            &raw_state_ids,
            &validated.state,
            2,
            128,
            OverflowPolicy::Truncate,
            None,
            &norm_id,
        )
        .unwrap();
        let (_, plan_q2_meta, plan_q2_passes) = &plan.staged[1];
        assert_eq!(plan_q2_meta.input_tokens(), full_q2_meta.input_tokens());
        let mut combined = plan.prefix_ids.clone();
        combined.extend_from_slice(&plan_q2_passes[0].input_ids);
        assert_eq!(combined, full_q2_passes[0].input_ids);
        assert_eq!(
            plan_q2_passes[0].adapter.as_deref(),
            Some("ad_shared")
        );

        // Shared truncation across longest suffix + OverflowPolicy::Error guard
        let long_state_ids: Vec<u32> = (0..180).map(|i| 10 + (i % 40)).collect();
        let trunc_plan = try_prepare_prefix_kv_batch(
            &state.engine,
            true,
            &long_state_ids,
            &grouped,
            false,
            &validated,
            &other_qids,
            2,
            64,
            OverflowPolicy::Truncate,
            0.0,
            512,
            &norm_id,
        )
        .unwrap()
        .expect("expected truncated prefix plan");
        for (_qid, meta, passes) in &trunc_plan.staged {
            assert!(meta.is_truncated());
            assert!(meta.dropped_state_tokens() > 0);
            for p in passes {
                assert!(trunc_plan.prefix_ids.len() + p.unpadded_len <= 64);
            }
        }
        let err = try_prepare_prefix_kv_batch(
            &state.engine,
            true,
            &long_state_ids,
            &grouped,
            false,
            &validated,
            &other_qids,
            2,
            64,
            OverflowPolicy::Error,
            0.0,
            512,
            &norm_id,
        )
        .err()
        .expect("expected OverflowPolicy::Error failure");
        assert!(err.contains("on_overflow='error'"));
    }

    #[cfg(not(feature = "flash-attn"))]
    #[tokio::test]
    async fn test_batcher_submit_with_prefix_requires_flash_attn_on_cpu() {
        let (_dir, state) = make_test_state(vec![]);
        let suffix = crate::render::assemble_sequence(
            &[],
            &[10, 11],
            &[vec![12], vec![13]],
            0,
            state.engine.tokenizer.bos_id,
            state.engine.tokenizer.sep_id,
            64,
            OverflowPolicy::Truncate,
        )
        .unwrap();
        let err = state
            .batcher
            .submit_with_prefix_timed(vec![1, 10, 11], None, vec![suffix], false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("flash-attn"));
    }

    #[tokio::test]
    async fn test_eg2_intra_request_media_dedup_no_store_and_cross_request_lru_cache() {
        use base64::Engine as _;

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
        let eg2 = engine.eg2.as_ref().unwrap().clone();
        assert!(engine.media_cache.is_enabled());

        let batcher = DynamicBatcher::spawn(
            engine.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 200,
                queue_capacity: 64,
            },
        );
        let state = Arc::new(AppState {
            engine: engine.clone(),
            batcher,
            default_orders: 1,
            orders_margin: 0.0,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);

        let img24 = image::RgbImage::from_fn(24, 24, |x, y| {
            image::Rgb([(x * 9 % 255) as u8, (y * 9 % 255) as u8, 80])
        });
        let mut png24 = Vec::new();
        image::DynamicImage::ImageRgb8(img24)
            .write_to(&mut std::io::Cursor::new(&mut png24), image::ImageFormat::Png)
            .unwrap();
        let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png24);
        let img0_key = raw_image_asset_key(
            &png24,
            engine.vision_patch_size(),
            engine.resolve_max_patches(false, None),
        );

        let wav0 = make_tiny_wav();
        let mut wav1 = wav0.clone();
        if let Some(last) = wav1.last_mut() {
            *last ^= 0x3F;
        }
        let wav0_b64 = base64::engine::general_purpose::STANDARD.encode(&wav0);
        let wav1_b64 = base64::engine::general_purpose::STANDARD.encode(&wav1);

        let mk_r4_req = |aud_b64: &str| {
            serde_json::json!({
                "model": "herb-omni",
                "state": { "scene": "img0", "clip": "aud0", "note": "Check" },
                "assets": {
                    "img0": { "type": "image", "format": "png", "data_base64": png_b64 },
                    "aud0": { "type": "audio", "format": "wav", "data_base64": aud_b64 }
                },
                "questions": {
                    "q_av": { "type": "noul", "instructions": "Healthy?" },
                    "q_vis": { "type": "noul", "instructions": "Healthy `scene`?" },
                    "q_aud": { "type": "noul", "instructions": "Audio `clip`?" },
                    "q_box": { "type": "box", "instructions": "Locate `scene`" }
                }
            })
        };

        // 1. With `Cache-Control: no-store`: intra-request dedup encodes img0 + aud0 strictly 1x
        // across all 4 heterogeneous R4/box groups, AND persists nothing into engine.media_cache.
        let r4_req = mk_r4_req(&wav0_b64);
        let (st1, ans1) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("cache-control", "no-store")
                .body(Body::from(r4_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st1, StatusCode::OK, "no-store req1 failed: {ans1}");
        assert_eq!(eg2.vision_encode_count(), 1, "img0 must encode strictly 1x across R4+box");
        assert_eq!(eg2.audio_encode_count(), 1, "aud0 must encode strictly 1x across R4");
        assert!(
            !engine.media_cache.contains(&img0_key),
            "no-store request must NOT populate engine.media_cache"
        );

        // 2. Second `Cache-Control: no-store` request never hits cross-request cache,
        // while STILL encoding img0 + aud0 only 1x within the request.
        let (st2, _) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("cache-control", "no-store")
                .body(Body::from(r4_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st2, StatusCode::OK);
        assert_eq!(eg2.vision_encode_count(), 2);
        assert_eq!(eg2.audio_encode_count(), 2);
        assert!(!engine.media_cache.contains(&img0_key));

        // 3. Caching enabled (no `no-store` header): populates per-asset MediaContextCache on miss.
        let (st3, _) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(r4_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st3, StatusCode::OK);
        assert_eq!(eg2.vision_encode_count(), 3);
        assert_eq!(eg2.audio_encode_count(), 3);
        assert!(engine.media_cache.contains(&img0_key));

        // 4. Repeat request without `no-store` hits MediaContextCache for both img0 & aud0 (0 new encodes)
        // and produces identical answers.
        let (st4, ans4) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(r4_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st4, StatusCode::OK);
        assert_eq!(eg2.vision_encode_count(), 3, "expected MediaContextCache vision hit");
        assert_eq!(eg2.audio_encode_count(), 3, "expected MediaContextCache audio hit");
        for qk in ["q_av", "q_vis", "q_aud"] {
            let d = (ans1["answers"][qk]["noul"].as_f64().unwrap()
                - ans4["answers"][qk]["noul"].as_f64().unwrap())
            .abs();
            assert!(d < 1e-6, "{qk} cached answer drift d={d}");
        }

        // 5. Partial reuse across requests: cached img0 + fresh aud1 hits img0 (0 ViT encode) & encodes only aud1.
        let r4_new_aud = mk_r4_req(&wav1_b64);
        let (st5, _) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(r4_new_aud.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st5, StatusCode::OK);
        assert_eq!(eg2.vision_encode_count(), 3, "img0 should stay cached alongside new aud1");
        assert_eq!(eg2.audio_encode_count(), 4, "fresh aud1 should encode strictly 1x");
    }

    #[tokio::test]
    async fn test_eg2_omni_span_head_sentencepiece_utf16_r6_tap_and_default_aliases() {
        let dir = tempfile::tempdir().unwrap();
        crate::model::eg2_omni::write_synthetic_eg2_full_bundle_with_opts(dir.path(), true, true)
            .unwrap();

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
        assert!(engine.is_eg2());
        assert!(engine.capabilities.span);
        assert!(!engine.capabilities.router);
        assert!(!engine.capabilities.guardrail_tool);

        let batcher = DynamicBatcher::spawn(
            engine.clone(),
            BatcherConfig {
                max_batch_size: 8,
                max_batch_tokens: 4096,
                batch_wait_us: 200,
                queue_capacity: 64,
            },
        );
        let state = Arc::new(AppState {
            engine,
            batcher,
            default_orders: 1,
            orders_margin: 0.25,
            orders_inline_max_tokens: 512,
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys: vec![],
            device_label: "cpu".into(),
            accel: Default::default(),
        });
        let app = build_router(state);

        // 1. /health exposes span=true while disabled adapters remain false
        let (st, health) = call_json(
            &app,
            Request::builder().uri("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(health["capabilities"]["span"], true);
        assert_eq!(health["capabilities"]["router"], false);
        assert_eq!(health["capabilities"]["guardrail_tool"], false);
        assert_eq!(health["prefix_kv_supported"], false);

        // 2. Default unified-omni fleet aliases must ALL return 200 and produce identical answers
        //    without --model-aliases, while delisted herb-380m returns HTTP 400.
        let mut ref_noul: Option<f64> = None;
        for alias in [
            "herb-omni",
            "herb-omni-v3",
            "herb-omni-next",
            "herb-omni-v4",
            "herb-150m",
        ] {
            let alias_req = serde_json::json!({
                "model": alias,
                "state": "State tok0 tok1",
                "questions": {
                    "q": { "type": "noul", "instructions": "Healthy?" }
                }
            });
            let (ast, abody) = call_json(
                &app,
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(alias_req.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(ast, StatusCode::OK, "alias {alias} rejected: {abody}");
            assert!(abody["usage"].get("output_tokens").is_none());
            let p_noul = abody["answers"]["q"]["noul"].as_f64().unwrap();
            match ref_noul {
                None => ref_noul = Some(p_noul),
                Some(r) => assert!(
                    (p_noul - r).abs() < 1e-12,
                    "alias {alias} diverged from herb-omni: {p_noul} vs {r}"
                ),
            }
        }
        let delisted_req = serde_json::json!({
            "model": "herb-380m",
            "state": "State tok0 tok1",
            "questions": {
                "q": { "type": "noul", "instructions": "Healthy?" }
            }
        });
        let (dst, _) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(delisted_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(dst, StatusCode::BAD_REQUEST, "delisted herb-380m should be rejected by default");

        // 3. SentencePiece Metaspace span extraction + non-BMP emoji UTF-16 alignment + mixed noul
        let target_log = "Alert 😀 token99 here";
        let span_req = serde_json::json!({
            "model": "herb-omni-next",
            "state": {
                "ctx": "State Extract",
                "log": target_log
            },
            "questions": {
                "q_span": {
                    "type": "span",
                    "mode": "pii",
                    "target": "log",
                    "instructions": "Extract pii",
                    "labels": {
                        "pii": "personal identifier",
                        "email": "email address"
                    },
                    "threshold": 0.4,
                    "max_spans": 4,
                    "allow_overlap": false
                },
                "q_noul": {
                    "type": "noul",
                    "instructions": "Healthy?"
                }
            }
        });
        let (st_sp, sp_body) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(span_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_sp, StatusCode::OK, "span request failed: {sp_body}");
        assert!(sp_body["usage"].get("output_tokens").is_none());
        let span_ans = &sp_body["answers"]["q_span"];
        assert_eq!(span_ans["type"], "span");
        assert_eq!(span_ans["mode"], "pii");
        assert_eq!(span_ans["target"], "log");
        assert_eq!(
            span_ans["target_char_len"].as_u64().unwrap() as usize,
            target_log.chars().count()
        );
        let spans = span_ans["spans"].as_array().unwrap();
        assert!(!spans.is_empty(), "expected >= 1 span from SpanBilinearHead, got {sp_body}");

        let target_chars: Vec<char> = target_log.chars().collect();
        let mut saw_post_emoji = false;
        for sp in spans {
            let s = sp["start"].as_u64().unwrap() as usize;
            let e = sp["end"].as_u64().unwrap() as usize;
            let txt = sp["text"].as_str().unwrap();
            assert!(!txt.starts_with('▁'), "raw SentencePiece marker leaked: {txt:?}");
            let expected: String = target_chars[s..e].iter().collect();
            assert_eq!(txt, expected, "scalar offset mismatch: {sp}");
            if txt == "token99" || txt == "here" {
                saw_post_emoji = true;
                let u0 = sp["utf16_start"].as_u64().expect("missing utf16_start after non-BMP emoji") as usize;
                let u1 = sp["utf16_end"].as_u64().expect("missing utf16_end after non-BMP emoji") as usize;
                let exp_u0: usize = target_chars[..s].iter().map(|c| c.len_utf16()).sum();
                let exp_u1: usize = exp_u0 + txt.encode_utf16().count();
                assert_eq!((u0, u1), (exp_u0, exp_u1), "UTF-16 alignment mismatch: {sp}");
                assert_eq!(u0, s + 1);
                assert_eq!(u1, e + 1);
            }
        }
        assert!(saw_post_emoji, "expected at least one post-emoji span ('token99'/'here'), got {spans:?}");

        // 4. Unsupported TaskLoRA adapter still returns HTTP 400 when router=false
        let bad_adapter = serde_json::json!({
            "model": "herb-omni",
            "adapter": "router",
            "state": "State tok0 tok1",
            "questions": { "q": { "type": "noul", "instructions": "Healthy?" } }
        });
        let (st_bad, _) = call_json(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(bad_adapter.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_bad, StatusCode::BAD_REQUEST);
    }
}
