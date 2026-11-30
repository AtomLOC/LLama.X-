//! Tiny JSON reader/writer, enough for the Goose execution plans and the
//! `--json` outputs of the CLI. No external crates.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(key),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|n| n as usize)
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Result<Json, String> {
        let b: Vec<char> = s.chars().collect();
        let mut i = 0usize;
        let v = parse_val(&b, &mut i, 0)?;
        skip_ws(&b, &mut i);
        if i != b.len() {
            return Err(format!("trailing characters at {i}"));
        }
        Ok(v)
    }

    /// `Err` past `MAX_DEPTH`. The parser is bounded there, so a document that
    /// parsed fine always stringifies - but a tree built programmatically (the
    /// `obj`/`arr` helpers take any `Json`) had no bound until now, and the
    /// recursion in `write` is the same stack risk the parser used to have.
    pub fn stringify(&self, indent: usize) -> Result<String, String> {
        let mut out = String::new();
        self.write(&mut out, indent, 0)?;
        Ok(out)
    }

    fn write(&self, out: &mut String, indent: usize, level: usize) -> Result<(), String> {
        if level as u32 > MAX_DEPTH {
            return Err(format!(
                "json: nesting deeper than {MAX_DEPTH} levels at stringify; a tree this deep was not parsed, it was built"
            ));
        }
        let pad = |n: usize| " ".repeat(n);
        // The match emits bytes and returns (); errors propagate through `?`
        // on the recursive calls and the depth check above.
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            Json::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Json::Arr(a) => {
                if a.is_empty() {
                    out.push_str("[]");
                    return Ok(());
                }
                out.push('[');
                for (k, v) in a.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    if indent > 0 {
                        out.push('\n');
                        out.push_str(&pad(indent * (level + 1)));
                    }
                    v.write(out, indent, level + 1)?;
                }
                if indent > 0 {
                    out.push('\n');
                    out.push_str(&pad(indent * level));
                }
                out.push(']');
            }
            Json::Obj(m) => {
                if m.is_empty() {
                    out.push_str("{}");
                    return Ok(());
                }
                out.push('{');
                for (k, (key, v)) in m.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    if indent > 0 {
                        out.push('\n');
                        out.push_str(&pad(indent * (level + 1)));
                    }
                    out.push('"');
                    out.push_str(key);
                    out.push_str("\":");
                    if indent > 0 {
                        out.push(' ');
                    }
                    v.write(out, indent, level + 1)?;
                }
                if indent > 0 {
                    out.push('\n');
                    out.push_str(&pad(indent * level));
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

pub fn obj(pairs: Vec<(&str, Json)>) -> Json {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    Json::Obj(m)
}

pub fn arr(items: Vec<Json>) -> Json {
    Json::Arr(items)
}

pub fn num<T: Into<f64>>(v: T) -> Json {
    Json::Num(v.into())
}

pub fn s(v: &str) -> Json {
    Json::Str(v.to_string())
}

fn skip_ws(b: &[char], i: &mut usize) {
    while *i < b.len() && (b[*i] == ' ' || b[*i] == '\n' || b[*i] == '\r' || b[*i] == '\t') {
        *i += 1;
    }
}

/// How deep a document may nest. `parse_val` is recursive, so without a bound a
/// 200 KB plan file of `[[[[...` runs the process out of stack instead of being
/// rejected (measured: `thread 'main' has overflowed its stack`, exit 3). A plan
/// is an object of scalars and one string array, and 64 levels is far past
/// anything a real generator emits, so this costs legitimate inputs nothing.
const MAX_DEPTH: u32 = 64;

fn parse_val(b: &[char], i: &mut usize, depth: u32) -> Result<Json, String> {
    // Checked here rather than at the call sites: every recursion goes through
    // this function, so one guard covers objects, arrays and mixed nesting.
    if depth > MAX_DEPTH {
        return Err(format!("json nests deeper than {MAX_DEPTH} levels at {i}"));
    }
    skip_ws(b, i);
    if *i >= b.len() {
        return Err("unexpected end of json".into());
    }
    match b[*i] {
        '{' => {
            *i += 1;
            let mut m = BTreeMap::new();
            skip_ws(b, i);
            if *i < b.len() && b[*i] == '}' {
                *i += 1;
                return Ok(Json::Obj(m));
            }
            loop {
                skip_ws(b, i);
                let k = match parse_val(b, i, depth + 1)? {
                    Json::Str(s) => s,
                    _ => return Err("object key must be a string".into()),
                };
                skip_ws(b, i);
                if *i >= b.len() || b[*i] != ':' {
                    return Err("expected ':'".into());
                }
                *i += 1;
                let v = parse_val(b, i, depth + 1)?;
                m.insert(k, v);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == ',' {
                    *i += 1;
                    continue;
                }
                if *i < b.len() && b[*i] == '}' {
                    *i += 1;
                    break;
                }
                return Err("expected ',' or '}'".into());
            }
            Ok(Json::Obj(m))
        }
        '[' => {
            *i += 1;
            let mut a = Vec::new();
            skip_ws(b, i);
            if *i < b.len() && b[*i] == ']' {
                *i += 1;
                return Ok(Json::Arr(a));
            }
            loop {
                a.push(parse_val(b, i, depth + 1)?);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == ',' {
                    *i += 1;
                    continue;
                }
                if *i < b.len() && b[*i] == ']' {
                    *i += 1;
                    break;
                }
                return Err("expected ',' or ']'".into());
            }
            Ok(Json::Arr(a))
        }
        '"' => {
            *i += 1;
            let mut out = String::new();
            while *i < b.len() {
                let c = b[*i];
                if c == '"' {
                    *i += 1;
                    return Ok(Json::Str(out));
                }
                if c == '\\' {
                    *i += 1;
                    if *i >= b.len() {
                        break;
                    }
                    let e = b[*i];
                    *i += 1;
                    match e {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        '/' => out.push('/'),
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        'u' => {
                            if *i + 4 <= b.len() {
                                let hex: String = b[*i..*i + 4].iter().collect();
                                *i += 4;
                                if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                                    out.push(char::from_u32(cp).unwrap_or('?'));
                                }
                            }
                        }
                        other => out.push(other),
                    }
                    continue;
                }
                out.push(c);
                *i += 1;
            }
            Err("unterminated string".into())
        }
        't' => {
            if b[*i..].starts_with(&['t', 'r', 'u', 'e']) {
                *i += 4;
                Ok(Json::Bool(true))
            } else {
                Err("bad literal".into())
            }
        }
        'f' => {
            if b[*i..].starts_with(&['f', 'a', 'l', 's', 'e']) {
                *i += 5;
                Ok(Json::Bool(false))
            } else {
                Err("bad literal".into())
            }
        }
        'n' => {
            if b[*i..].starts_with(&['n', 'u', 'l', 'l']) {
                *i += 4;
                Ok(Json::Null)
            } else {
                Err("bad literal".into())
            }
        }
        _ => {
            let start = *i;
            while *i < b.len()
                && (b[*i].is_ascii_digit()
                    || b[*i] == '-'
                    || b[*i] == '+'
                    || b[*i] == '.'
                    || b[*i] == 'e'
                    || b[*i] == 'E')
            {
                *i += 1;
            }
            let lit: String = b[start..*i].iter().collect();
            lit.parse::<f64>()
                .map(Json::Num)
                .map_err(|_| format!("bad number `{lit}`"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan file is untrusted input, and `parse_val` recurses per nesting
    /// level. 200_000 levels of `[` is a 400 KB file that used to take the
    /// process down with a stack overflow instead of returning an error.
    #[test]
    fn deep_nesting_is_an_error_not_a_crash() {
        let n = 200_000;
        let doc = format!("{}{}", "[".repeat(n), "]".repeat(n));
        let err = match Json::parse(&doc) {
            Ok(_) => panic!("deeply nested json parsed instead of being rejected"),
            Err(e) => e,
        };
        assert!(err.contains("nests deeper"), "unexpected error: {err}");
    }

    #[test]
    fn realistic_nesting_still_parses() {
        // A plan with a schedule array and a nested tensor_mix object is 3 deep.
        let src = r#"{"arch":"llama","schedule":["a","b"],"tensor_mix":{"q4_0":38,"q8_0":0}}"#;
        let v = Json::parse(src).expect("realistic plan shape must parse");
        assert_eq!(v.get("arch").and_then(|x| x.as_str()), Some("llama"));
        let mut deep = String::new();
        for _ in 0..60 {
            deep.push('[');
        }
        deep.push('1');
        for _ in 0..60 {
            deep.push(']');
        }
        assert!(Json::parse(&deep).is_ok(), "60 levels is inside the budget");
    }

    /// `write` recurses too, so a tree built programmatically - not parsed -
    /// must hit the same bound loudly instead of taking the stack down. The
    /// helpers `obj`/`arr` accept any `Json`, so nothing stops a caller from
    /// building 200 levels.
    #[test]
    fn stringifying_a_deeply_built_tree_errors_instead_of_crashing() {
        let mut v = Json::Num(0.0);
        for _ in 0..200 {
            v = arr(vec![v]);
        }
        let err = match v.stringify(0) {
            Ok(_) => panic!("a 200-deep built tree stringified; the bound is not enforced"),
            Err(e) => e,
        };
        assert!(err.contains("deeper than"), "unexpected error: {err}");
    }

    #[test]
    fn a_max_depth_parse_round_trips_through_stringify() {
        // Exactly 64 levels: what parse allows, stringify must emit back.
        let mut v = Json::Num(1.0);
        for _ in 0..64 {
            v = arr(vec![v]);
        }
        let text = v.stringify(0).expect("64 levels stringifies");
        assert_eq!(Json::parse(&text).expect("reparse"), v);
    }
}
