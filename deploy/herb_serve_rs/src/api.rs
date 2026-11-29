use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{Map, Value};
use std::sync::Arc;

use crate::batcher::DynamicBatcher;
use crate::model::HerbEngine;
use crate::render::{
    format_legacy_answer, format_systemone_answer, prepare_choice_passes, prepare_noul_passes,
    prepare_score_passes, prepare_score_passes_from_map, OverflowPolicy, PreparedQuestionMeta,
    SequencePass,
};

pub struct AppState {
    pub engine: Arc<HerbEngine>,
    pub batcher: DynamicBatcher,
    pub default_orders: usize,
    pub max_seq_len: usize,
    pub standard_max_seq_len: Option<usize>,
    pub long_context_max_seq_len: Option<usize>,
    pub on_overflow: OverflowPolicy,
    pub api_keys: Vec<String>,
    pub device_label: String,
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
    Box,
}

fn validate_systemone_request(
    root: &Value,
    strict: bool,
) -> Result<(Option<String>, Value, IndexMap<String, ParsedQuestion>, bool, Option<usize>, Option<bool>), Vec<ValidationErrorItem>> {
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

    // assets
    let mut has_assets = false;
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
                    has_assets = true;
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
                        if aobj.get("type").and_then(|t| t.as_str()) != Some("image") {
                            errs.push(ValidationErrorItem {
                                loc: vec![
                                    Value::String("body".into()),
                                    Value::String("assets".into()),
                                    Value::String(ak.clone()),
                                    Value::String("type".into()),
                                ],
                                msg: "Input should be 'image'".into(),
                                err_type: "literal_error".into(),
                            });
                        }
                        if let Some(fmt) = aobj.get("format").filter(|v| !v.is_null()) {
                            if !matches!(fmt.as_str(), Some("png" | "jpg" | "jpeg")) {
                                errs.push(ValidationErrorItem {
                                    loc: vec![
                                        Value::String("body".into()),
                                        Value::String("assets".into()),
                                        Value::String(ak.clone()),
                                        Value::String("format".into()),
                                    ],
                                    msg: "Input should be 'png', 'jpg' or 'jpeg'".into(),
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
                        parsed_questions.insert(qid.clone(), ParsedQuestion::Box);
                    }
                    _ => {
                        errs.push(ValidationErrorItem {
                            loc: vec![
                                Value::String("body".into()),
                                Value::String("questions".into()),
                                Value::String(qid.clone()),
                            ],
                            msg: "Input tag does not match any of 'noul', 'choice', 'score', 'box'"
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

    Ok((
        model,
        state,
        parsed_questions,
        has_assets,
        orders_override,
        calibrate_override,
    ))
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(serde_json::json!({
        "status": "ok",
        "device": state.device_label,
        "backend": "rust-candle",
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

async fn handle_keyed_eval(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Bytes,
    strict: bool,
) -> Response {
    if !check_bearer_auth(&headers, &state.api_keys) {
        return unauthorized();
    }

    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if strict && content_type.starts_with("multipart/form-data") {
        return bad_request(
            "Image assets and multipart/form-data requests require a vision-language model and are not supported by this text-only model.",
        );
    }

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

    let parsed_json: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return validation_error(vec![ValidationErrorItem {
                loc: loc_strs(&["body"]),
                msg: format!("JSON decode error: {e}"),
                err_type: "json_invalid".into(),
            }]);
        }
    };

    let (req_model, req_state, questions, has_assets, orders_override, calibrate_override) =
        match validate_systemone_request(&parsed_json, strict) {
            Ok(v) => v,
            Err(errs) => return validation_error(errs),
        };

    if strict {
        let model_str = req_model.as_deref().unwrap_or("");
        if !state.engine.catalog.is_accepted(model_str) {
            return bad_request(format!(
                "Unknown model {model_str:?}. Available models: {:?}",
                state.engine.catalog.sorted_names()
            ));
        }
    }

    if has_assets {
        return bad_request(
            "Image assets require a vision-language model and are not supported by this text-only model.",
        );
    }

    for q in questions.values() {
        if matches!(q, ParsedQuestion::Box) {
            return bad_request(
                "Box questions require a vision-language model and are not supported by this text-only model.",
            );
        }
    }

    let seq_limit = if long_context {
        state.long_context_max_seq_len.unwrap_or(state.max_seq_len)
    } else {
        state.standard_max_seq_len.unwrap_or(state.max_seq_len)
    };
    let orders = orders_override.unwrap_or(state.default_orders).clamp(1, 4);
    let calibrate = calibrate_override.unwrap_or(true);

    let raw_state_ids = match state.engine.tokenizer.encode_state(&req_state, true) {
        Ok(ids) => ids,
        Err(e) => return bad_request(e.to_string()),
    };

    let mut all_passes: Vec<SequencePass> = Vec::new();
    let mut prepared: Vec<(String, PreparedQuestionMeta, usize, usize)> =
        Vec::with_capacity(questions.len());

    for (qid, q) in &questions {
        let prep = match q {
            ParsedQuestion::Noul {
                instructions,
                criteria_true,
                criteria_false,
            } => prepare_noul_passes(
                &state.engine.tokenizer,
                &raw_state_ids,
                instructions.as_ref(),
                criteria_true.as_ref(),
                criteria_false.as_ref(),
                seq_limit,
                state.on_overflow,
            ),
            ParsedQuestion::Choice {
                instructions,
                criteria,
            } => prepare_choice_passes(
                &state.engine.tokenizer,
                &raw_state_ids,
                instructions.as_ref(),
                criteria,
                orders,
                seq_limit,
                state.on_overflow,
            ),
            ParsedQuestion::Score {
                instructions,
                criteria,
            } => prepare_score_passes(
                &state.engine.tokenizer,
                &raw_state_ids,
                instructions.as_ref(),
                criteria,
                seq_limit,
                state.on_overflow,
            ),
            ParsedQuestion::Box => unreachable!(),
        };
        let (meta, q_passes) = match prep {
            Ok(p) => p,
            Err(e) => return bad_request(e.to_string()),
        };
        let start = all_passes.len();
        all_passes.extend(q_passes);
        prepared.push((qid.clone(), meta, start, all_passes.len()));
    }

    let all_logits = match state.batcher.submit_many(all_passes, calibrate).await {
        Ok(l) => l,
        Err(e) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({ "detail": format!("Inference error: {e}") }),
            );
        }
    };

    let mut answers_map = Map::new();
    let mut total_input_tokens: usize = 0;
    for (qid, meta, start, end) in prepared {
        total_input_tokens += meta.input_tokens();
        match format_systemone_answer(&meta, &all_logits[start..end], strict) {
            Ok(ans) => {
                answers_map.insert(qid, ans);
            }
            Err(e) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    serde_json::json!({ "detail": format!("Formatting error: {e}") }),
                );
            }
        }
    }

    Json(serde_json::json!({
        "model": state.engine.catalog.model_name,
        "answers": Value::Object(answers_map),
        "usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": 0,
        }
    }))
    .into_response()
}

async fn v1_systemone(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_keyed_eval(state, headers, body, true).await
}

async fn v1_predict(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_keyed_eval(state, headers, body, false).await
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

fn prepare_legacy_item(
    state: &AppState,
    raw_state_ids: &[u32],
    spec: &Value,
    default_kind: Option<&str>,
    default_orders: usize,
    default_max_seq_len: usize,
    default_overflow: OverflowPolicy,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>), String> {
    if let Value::String(s) = spec {
        return prepare_noul_passes(
            &state.engine.tokenizer,
            raw_state_ids,
            Some(&Value::String(s.clone())),
            None,
            None,
            default_max_seq_len,
            default_overflow,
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
            prepare_noul_passes(
                &state.engine.tokenizer,
                raw_state_ids,
                q_val,
                c_true,
                c_false,
                max_seq_len,
                overflow,
            )
            .map_err(|e| e.to_string())
        }
        "choice" => {
            let Some(opts) = options else {
                return Err("`options` (or `criteria`) is required when kind='choice'.".to_string());
            };
            let opt_map = options_value_to_map(opts)?;
            prepare_choice_passes(
                &state.engine.tokenizer,
                raw_state_ids,
                q_val,
                &opt_map,
                orders,
                max_seq_len,
                overflow,
            )
            .map_err(|e| e.to_string())
        }
        "score" => {
            let Some(src) = levels.or(options) else {
                return Err("`levels` (or `criteria`) is required when kind='score'.".to_string());
            };
            match src {
                Value::Array(arr) => prepare_score_passes(
                    &state.engine.tokenizer,
                    raw_state_ids,
                    q_val,
                    arr,
                    max_seq_len,
                    overflow,
                )
                .map_err(|e| e.to_string()),
                Value::Object(map) => {
                    let mut imap = IndexMap::with_capacity(map.len());
                    for (k, v) in map {
                        imap.insert(k.clone(), if v.is_null() { None } else { Some(v.clone()) });
                    }
                    prepare_score_passes_from_map(
                        &state.engine.tokenizer,
                        raw_state_ids,
                        q_val,
                        &imap,
                        max_seq_len,
                        overflow,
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
    if !check_bearer_auth(&headers, &state.api_keys) {
        return unauthorized();
    }

    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("Invalid JSON payload: {e}")),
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
            let req_state = item_obj.get("state").cloned().unwrap_or(Value::Null);
            let req_parse = item_obj
                .get("parse_json_state")
                .and_then(|v| v.as_bool())
                .unwrap_or(parse_json_state);
            let state_ids = match state.engine.tokenizer.encode_state(&req_state, req_parse) {
                Ok(ids) => ids,
                Err(e) => return bad_request(e.to_string()),
            };
            let (meta, passes) = match prepare_legacy_item(
                &state,
                &state_ids,
                item,
                default_kind,
                orders,
                max_seq_len,
                overflow,
            ) {
                Ok(p) => p,
                Err(msg) => return bad_request(msg),
            };
            let start = all_passes.len();
            all_passes.extend(passes);
            metas.push((meta, start, all_passes.len()));
        }
        let all_logits = match state.batcher.submit_many(all_passes, calibrate).await {
            Ok(l) => l,
            Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": e.to_string()})),
        };
        let mut out = Vec::with_capacity(metas.len());
        for (meta, s, e) in metas {
            match format_legacy_answer(&meta, &all_logits[s..e]) {
                Ok(v) => out.push(v),
                Err(err) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": err.to_string()})),
            }
        }
        return Json(Value::Array(out)).into_response();
    }

    // 2. Shared-state multi-question batch: dict (keyed) or list
    if let Some(q_val) = payload.get("questions") {
        if q_val.is_object() {
            let unwrapped_bytes = match serde_json::to_vec(&Value::Object(payload)) {
                Ok(b) => Bytes::from(b),
                Err(e) => return bad_request(e.to_string()),
            };
            return handle_keyed_eval(state, headers, unwrapped_bytes, false).await;
        }
        if let Value::Array(q_list) = q_val {
            if q_list.is_empty() {
                return Json(Value::Array(Vec::new())).into_response();
            }
            let req_state = payload.get("state").cloned().unwrap_or(Value::Null);
            let state_ids = match state.engine.tokenizer.encode_state(&req_state, parse_json_state) {
                Ok(ids) => ids,
                Err(e) => return bad_request(e.to_string()),
            };
            let mut all_passes = Vec::new();
            let mut metas = Vec::with_capacity(q_list.len());
            for item in q_list {
                let (meta, passes) = match prepare_legacy_item(
                    &state,
                    &state_ids,
                    item,
                    default_kind,
                    orders,
                    max_seq_len,
                    overflow,
                ) {
                    Ok(p) => p,
                    Err(msg) => return bad_request(msg),
                };
                let start = all_passes.len();
                all_passes.extend(passes);
                metas.push((meta, start, all_passes.len()));
            }
            let all_logits = match state.batcher.submit_many(all_passes, calibrate).await {
                Ok(l) => l,
                Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": e.to_string()})),
            };
            let mut out = Vec::with_capacity(metas.len());
            for (meta, s, e) in metas {
                match format_legacy_answer(&meta, &all_logits[s..e]) {
                    Ok(v) => out.push(v),
                    Err(err) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": err.to_string()})),
                }
            }
            return Json(Value::Array(out)).into_response();
        }
        return bad_request("`questions` must be a dict `{qid: spec}` or a list of question strings/objects.");
    }

    // 3. Single decision: choose / verify (noul) / score
    if payload.get("question").is_none() && payload.get("instructions").is_none() {
        return bad_request(
            "Invalid payload: provide `question` (single decision), `questions` (ask_many / predict), or `requests` (decide_batch).",
        );
    }
    let req_state = payload.get("state").cloned().unwrap_or(Value::Null);
    let state_ids = match state.engine.tokenizer.encode_state(&req_state, parse_json_state) {
        Ok(ids) => ids,
        Err(e) => return bad_request(e.to_string()),
    };
    let spec_val = Value::Object(payload);
    let (meta, passes) = match prepare_legacy_item(
        &state,
        &state_ids,
        &spec_val,
        default_kind,
        orders,
        max_seq_len,
        overflow,
    ) {
        Ok(p) => p,
        Err(msg) => return bad_request(msg),
    };
    let all_logits = match state.batcher.submit_many(passes, calibrate).await {
        Ok(l) => l,
        Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, serde_json::json!({"detail": e.to_string()})),
    };
    match format_legacy_answer(&meta, &all_logits) {
        Ok(v) => Json(v).into_response(),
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
            max_seq_len: 256,
            standard_max_seq_len: None,
            long_context_max_seq_len: Some(256),
            on_overflow: OverflowPolicy::Truncate,
            api_keys,
            device_label: "cpu".into(),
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
        assert_eq!(body["usage"]["output_tokens"], 0);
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
}
