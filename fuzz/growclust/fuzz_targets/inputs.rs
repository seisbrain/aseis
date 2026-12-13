//! Input file parsers: event lists (formats 0-3), station lists (0-2),
//! cross-correlation data and velocity models. Whatever parses and
//! formats must parse again and format to the same text.

#![no_main]

use aseis_growclust::io::{
    format_event_list, format_station_list, format_velocity_model, format_xcor, parse_event_list,
    parse_station_list, parse_velocity_model, parse_xcor,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&kind, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    match kind % 4 {
        0 => {
            let fmt = i64::from(kind / 4 % 5) - 1;
            if let Ok(ev) = parse_event_list(&text, fmt, "fuzz") {
                let _ = ev.index();
                if let Ok(out) = format_event_list(&ev, fmt) {
                    let again = parse_event_list(&out, fmt, "fuzz").expect("reparse events");
                    assert_eq!(format_event_list(&again, fmt).unwrap(), out);
                }
            }
        }
        1 => {
            let fmt = i64::from(kind / 4 % 4) - 1;
            if let Ok(st) = parse_station_list(&text, fmt, "fuzz") {
                let _ = st.index();
                if let Ok(out) = format_station_list(&st, fmt) {
                    let again = parse_station_list(&out, fmt, "fuzz").expect("reparse stations");
                    assert_eq!(format_station_list(&again, fmt).unwrap(), out);
                }
            }
        }
        2 => {
            if let Ok(x) = parse_xcor(&text, "fuzz") {
                let out = format_xcor(&x);
                let again = parse_xcor(&out, "fuzz").expect("reparse xcor");
                assert_eq!(format_xcor(&again), out);
            }
        }
        _ => {
            if let Ok(m) = parse_velocity_model(&text, "fuzz") {
                let out = format_velocity_model(&m);
                let again = parse_velocity_model(&out, "fuzz").expect("reparse model");
                assert_eq!(format_velocity_model(&again), out);
            }
        }
    }
});
