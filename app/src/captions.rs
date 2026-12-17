//! The line of text under the orb: Harold's words as he says them and, in the cascade, yours as
//! you talk. Nothing here knows about Wayland: `Feed` is filled by the conversation and the TTS
//! thread, and `Lines` decides, frame by frame, what is on screen.
//!
//! Harold's words are tagged with a position in the speaker's output, so each shows as it's said.
//! Neither voice says where its words are, so they are spread by length: at the usual speaking
//! rate while the audio is being made, then over the audio it really took. Flushing the speaker
//! drops the words that were never said.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::ui::Mode;

/// The model's function call starts here; nothing after it is speech.
pub const TOOL_CALL: &str = "<tool_call>";
/// More words than any reply has; past this the oldest go (nobody is taking them).
const MAX_PENDING: usize = 1024;
/// How long the last line stays after Harold stops, and how long a line takes to move away.
pub const LINGER: Duration = Duration::from_secs(3);
pub const MOVE: Duration = Duration::from_millis(250);
/// Once the speaker has been quiet this long, the next word is a new remark and starts a new line.
const PAUSE: Duration = Duration::from_millis(700);
/// How far a line rises as the next one replaces it, in logical px.
pub const RISE: f32 = 16.0;

/// A text's words as shown: without `<emotion>` and `[sound]` tags.
pub fn display_words(text: &str) -> Vec<String> {
    let mut out = String::new();
    let mut depth: Option<char> = None;
    for c in text.chars() {
        match (depth, c) {
            (None, '<') => depth = Some('>'),
            (None, '[') => depth = Some(']'),
            (Some(end), c) if c == end => {
                depth = None;
                out.push(' ');
            }
            (Some(_), _) => {}
            (None, c) => out.push(c),
        }
    }
    out.split_whitespace().map(str::to_string).collect()
}

/// Text said in one go, from `start` in the speaker's output: a sentence, or a streamed reply.
#[derive(Clone, Copy, Debug)]
pub struct Passage {
    id: u64,
    start: u64,
    chars: usize, // so far
}

struct Timed {
    at: u64,
    word: String,
    passage: u64,
    chars: usize, // in the passage before it
}

/// Words waiting for their audio, and what the user is saying.
pub struct Feed {
    pending: VecDeque<Timed>,
    stream: Option<Passage>, // the streamed reply
    partial: String,         // the start of a streamed word
    called: bool,            // its tool call began: the rest isn't speech
    passages: u64,
    per_char: f64, // samples a character takes to say, learnt as he speaks
    user: Option<Option<String>>, // a change to the user's text, not yet taken
    cut: bool, // flushed since the last word was taken
}

impl Default for Feed {
    fn default() -> Self {
        Self {
            pending: VecDeque::new(),
            stream: None,
            partial: String::new(),
            called: false,
            passages: 0,
            per_char: 24000.0 / 14.0,
            user: None,
            cut: false,
        }
    }
}

/// What `Feed::take` hands the overlay.
#[derive(Default, Debug, PartialEq)]
pub struct Taken {
    pub user: Option<Option<String>>,
    /// He was cut off before these words: they start a new line.
    pub cut: bool,
    pub words: Vec<String>,
    /// The words after them, already known: so a line can be laid out before it's all said.
    pub upcoming: Vec<String>,
}

impl Feed {
    fn push(&mut self, t: Timed) {
        if self.pending.len() >= MAX_PENDING {
            self.pending.pop_front();
        }
        self.pending.push_back(t);
    }

    fn passage(&mut self, start: u64) -> Passage {
        self.passages += 1;
        Passage { id: self.passages, start, chars: 0 }
    }

    /// The next word of `p`, not before `earliest`.
    fn add(&mut self, p: &mut Passage, word: String, earliest: u64) {
        let at = (p.start + (p.chars as f64 * self.per_char) as u64).max(earliest);
        let chars = p.chars;
        p.chars += word.chars().count() + 1;
        self.push(Timed { at, word, passage: p.id, chars });
    }

    /// A sentence whose audio will start at `start`.
    pub fn sentence(&mut self, start: u64, text: &str) -> Passage {
        let mut p = self.passage(start);
        for w in display_words(text) {
            self.add(&mut p, w, start);
        }
        p
    }

    /// All of the passage's audio is written, up to `end`: spread what's left over what it took.
    pub fn ended(&mut self, p: Passage, end: u64) {
        let took = end.saturating_sub(p.start);
        if took == 0 {
            self.pending.retain(|t| t.passage != p.id); // text without a sound
            return;
        }
        let per_char = took as f64 / p.chars.max(1) as f64;
        for t in self.pending.iter_mut().filter(|t| t.passage == p.id) {
            t.at = p.start + (t.chars as f64 * per_char) as u64;
        }
        if p.chars >= 20 {
            self.per_char = 0.6 * self.per_char + 0.4 * per_char;
        }
    }

    /// A streamed reply starts; its audio will too, at `start`.
    pub fn begin_stream(&mut self, start: u64) {
        self.partial.clear();
        self.called = false;
        self.stream = Some(self.passage(start));
    }

    /// More of the streamed reply, when `written` samples are: its text runs ahead of its audio.
    pub fn stream(&mut self, written: u64, delta: &str) {
        let Some(mut p) = self.stream.filter(|_| !self.called) else { return };
        self.partial.push_str(delta);
        let call = self.partial.find(TOOL_CALL);
        if let Some(i) = call {
            self.partial.truncate(i);
        }
        // only whole words; the last may go on, unless a tool call follows it
        let whole = match call {
            Some(_) => self.partial.len(),
            None => self.partial.rfind(char::is_whitespace).unwrap_or(0),
        };
        let words: String = self.partial.drain(..whole).collect();
        for w in display_words(&words) {
            self.add(&mut p, w, written);
        }
        self.stream = Some(p);
        self.called = call.is_some();
    }

    /// The streamed reply is complete, text and audio.
    pub fn end_stream(&mut self, end: u64) {
        let Some(mut p) = self.stream.take() else { return };
        for w in display_words(&std::mem::take(&mut self.partial)) {
            self.add(&mut p, w, 0);
        }
        self.ended(p, end);
    }

    /// The speaker was flushed: nothing waiting will be said.
    pub fn flush(&mut self) {
        self.pending.clear();
        self.partial.clear();
        self.stream = None;
        self.cut = true;
    }

    /// What the user has said so far in this turn (None: nothing, or it was dropped).
    pub fn set_user(&mut self, text: Option<String>) {
        self.user = Some(text.filter(|t| !t.trim().is_empty()));
    }

    /// The words being said once `played` samples have played, and any change to the user's text.
    pub fn take(&mut self, played: u64) -> Taken {
        let mut out = Taken { user: self.user.take(), ..Default::default() };
        while self.pending.front().is_some_and(|t| t.at < played) {
            out.words.push(self.pending.pop_front().unwrap().word);
        }
        if !out.words.is_empty() {
            out.cut = std::mem::take(&mut self.cut);
            out.upcoming = self.pending.iter().take(24).map(|t| t.word.clone()).collect();
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Who {
    Harold,
    User,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub text: String,
    pub who: Who,
    pub since: Instant, // when it appeared, or began to leave
    /// Laid out for this width (logical px), so words appearing one by one don't shift it.
    pub width: f32,
}

/// What's on screen: the current line and the one moving away.
pub struct Lines {
    pub current: Option<Line>,
    pub leaving: Option<(Line, f32)>, // and how far it rises
    room: (f32, f32, Instant), // the width kept for the text: from, to, and since when
    changed: Instant,
    ended: bool, // the next word starts a new line
    showed: bool, // there was a line at the last tick
    quiet: Option<Instant>, // since when nothing has been playing
}

impl Default for Lines {
    fn default() -> Self {
        Self { current: None, leaving: None, room: (0.0, 0.0, Instant::now()), changed: Instant::now(), ended: false, showed: false, quiet: None }
    }
}

impl Lines {
    /// He was cut off: what he says next starts a new line.
    pub fn end(&mut self) {
        self.ended = true;
    }

    /// Harold says `word`, and `upcoming` follow. `width` measures a line of text; `max` is all
    /// there is.
    pub fn word(&mut self, word: &str, upcoming: &[String], now: Instant, width: &mut impl FnMut(&str) -> f32, max: f32) {
        let ended = std::mem::take(&mut self.ended) || self.quiet.take().is_some_and(|t| now >= t + PAUSE);
        if let Some(l) = self.current.as_mut().filter(|l| l.who == Who::Harold && !ended) {
            let longer = format!("{} {word}", l.text);
            let w = width(&longer);
            if w <= max {
                l.text = longer;
                l.width = l.width.max(w);
                self.changed = now;
                return;
            }
        }
        // a new line, as wide as the words that will fill it
        let mut plan = word.to_string();
        for next in upcoming {
            let longer = format!("{plan} {next}");
            if width(&longer) > max {
                break;
            }
            plan = longer;
        }
        let width = width(&plan).min(max);
        self.next(Line { text: word.into(), who: Who::Harold, since: now, width }, now);
    }

    /// What the user has said so far: as much of its end as fits.
    pub fn user(&mut self, text: Option<&str>, now: Instant, width: &mut impl FnMut(&str) -> f32, max: f32) {
        let Some(text) = text else {
            if self.current.as_ref().is_some_and(|l| l.who == Who::User) {
                self.clear(now);
            }
            return;
        };
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut tail = words.join(" ");
        for i in 1..words.len() {
            if width(&tail) <= max {
                break;
            }
            tail = format!("…{}", words[i..].join(" "));
        }
        let w = width(&tail).min(max);
        match self.current.as_mut().filter(|l| l.who == Who::User) {
            Some(l) => {
                l.text = tail;
                l.width = w;
            }
            None => self.next(Line { text: tail, who: Who::User, since: now, width: w }, now),
        }
        self.changed = now;
    }

    fn next(&mut self, line: Line, now: Instant) {
        if let Some(old) = self.current.take() {
            self.leaving = Some((Line { since: now, ..old }, RISE));
        }
        self.current = Some(line);
        self.changed = now;
    }

    /// Fade the current line away where it is.
    pub fn clear(&mut self, now: Instant) {
        if let Some(old) = self.current.take() {
            self.leaving = Some((Line { since: now, ..old }, 0.0));
        }
    }

    /// Gone at once.
    pub fn reset(&mut self) {
        self.current = None;
        self.leaving = None;
        self.showed = false;
    }

    /// The width to show the text in, in logical px. It eases from one line's to the next's.
    pub fn room(&self, now: Instant) -> f32 {
        let (from, to, since) = self.room;
        from + (to - from) * progress(since, now)
    }

    /// Advance to `now`. Harold's line goes as soon as you start talking; the last line goes
    /// LINGER after its last word, once nothing is happening.
    pub fn tick(&mut self, now: Instant, mode: Mode) {
        if self.leaving.as_ref().is_some_and(|(l, _)| now >= l.since + MOVE) {
            self.leaving = None;
        }
        if mode == Mode::Speaking {
            self.quiet = None;
        } else {
            self.quiet.get_or_insert(now);
        }
        if let Some(to) = self.current.as_ref().map(|l| l.width).filter(|&w| w != self.room.1) {
            // nothing to grow from if nothing was showing
            let from = if self.leaving.is_some() || self.showed { self.room(now) } else { to };
            self.room = (from, to, now);
        }
        self.showed = self.current.is_some();
        let Some(who) = self.current.as_ref().map(|l| l.who) else { return };
        if (who == Who::Harold && mode == Mode::Listening) || (mode == Mode::Idle && now >= self.changed + LINGER) {
            self.clear(now);
        }
    }

    /// Something is moving, so it needs drawing every frame.
    pub fn animating(&self, now: Instant) -> bool {
        self.leaving.is_some() || self.current.as_ref().is_some_and(|l| now < l.since.max(self.room.2) + MOVE)
    }

    pub fn is_empty(&self) -> bool {
        self.current.is_none() && self.leaving.is_none()
    }
}

/// 0..1 through a move that started at `since`, eased.
pub fn progress(since: Instant, now: Instant) -> f32 {
    let t = (now.saturating_duration_since(since).as_secs_f32() / MOVE.as_secs_f32()).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn width(s: &str) -> f32 {
        s.chars().count() as f32 * 10.0
    }

    #[test]
    fn the_room_eases_between_lines() {
        let t = Instant::now();
        let mut l = Lines::default();
        l.user(Some("hello"), t, &mut width, 200.0);
        l.tick(t, Mode::Listening);
        assert_eq!(l.room(t), 50.0); // nothing to grow from
        l.user(Some("hello there"), t + MOVE, &mut width, 200.0);
        l.tick(t + MOVE, Mode::Listening);
        assert_eq!(l.room(t + MOVE), 50.0);
        assert!(l.animating(t + MOVE + MOVE / 2));
        assert_eq!(l.room(t + MOVE * 2), 110.0);
        assert!(!l.animating(t + MOVE * 2));
    }

    #[test]
    fn strips_tags() {
        assert_eq!(display_words("<happy> Great news! [laugh] It passed."), ["Great", "news!", "It", "passed."]);
        assert_eq!(display_words("a<sad>b"), ["a", "b"]);
    }

    #[test]
    fn streams_whole_words_until_a_tool_call() {
        let mut f = Feed::default();
        f.begin_stream(0);
        f.stream(0, "Sure, o");
        f.stream(0, "ne sec. <tool");
        f.stream(0, "_call>[look_into(request=\"x\")]");
        f.stream(0, " more");
        f.end_stream(40_000);
        assert_eq!(f.take(40_000).words, ["Sure,", "one", "sec."]);
    }

    #[test]
    fn streamed_text_that_runs_ahead_waits_for_the_voice() {
        let mut f = Feed::default();
        f.begin_stream(500);
        f.stream(500, "I'm Harold, a friendly assistant");
        assert!(f.take(500).words.is_empty()); // nothing has played yet
        assert_eq!(f.take(501).words, ["I'm"]);
        assert!(f.take(4000).words.is_empty());
        f.end_stream(500 + 33 * 1000); // 33 characters: he spoke fast
        assert_eq!(f.take(4501).words, ["Harold,"]);
        // a reply that was only text never shows
        f.begin_stream(9000);
        f.stream(9000, "Nothing to hear");
        f.flush();
        f.begin_stream(9000);
        f.stream(9000, "Nothing to hear");
        f.end_stream(9000);
        assert!(f.take(99_000).words.is_empty());
    }

    #[test]
    fn words_wait_for_their_audio() {
        let mut f = Feed::default();
        let p = f.sentence(1000, "One two three.");
        assert_eq!(f.take(1000).words, Vec::<String>::new());
        let t = f.take(1001);
        assert_eq!(t.words, ["One"]);
        assert_eq!(t.upcoming, ["two", "three."]);
        f.ended(p, 1000 + 15 * 4000); // it ran longer than guessed
        assert!(f.take(1000 + 4 * 4000).words.is_empty());
        assert_eq!(f.take(1000 + 8 * 4000 + 1).words, ["two", "three."]);
    }

    #[test]
    fn flushing_drops_what_was_never_said() {
        let mut f = Feed::default();
        f.sentence(0, "Said and not said");
        assert_eq!(f.take(1).words, ["Said"]);
        f.flush();
        assert!(f.take(1_000_000).words.is_empty());
        f.sentence(1_000_000, "Next");
        assert!(f.take(1_000_001).cut);
    }

    #[test]
    fn wraps_onto_a_new_line_that_rises() {
        let now = Instant::now();
        let mut l = Lines::default();
        let upcoming: Vec<String> = ["two", "three"].map(String::from).to_vec();
        l.word("one", &upcoming, now, &mut width, 100.0);
        assert_eq!(l.current.as_ref().unwrap().width, 70.0); // "one two" fits, "one two three" doesn't
        l.word("two", &[], now, &mut width, 100.0);
        l.word("three", &[], now, &mut width, 100.0);
        assert_eq!(l.current.as_ref().unwrap().text, "three");
        assert_eq!(l.leaving.as_ref().map(|(l, rise)| (l.text.as_str(), *rise)), Some(("one two", RISE)));
        l.tick(now + MOVE, Mode::Speaking);
        assert!(l.leaving.is_none());
    }

    #[test]
    fn a_new_remark_starts_a_new_line() {
        let now = Instant::now();
        let mut l = Lines::default();
        l.word("One", &[], now, &mut width, 100.0);
        l.end();
        l.word("two", &[], now, &mut width, 100.0);
        assert_eq!(l.current.as_ref().unwrap().text, "two");
        l.tick(now, Mode::Speaking);
        l.word("3", &[], now + 3 * PAUSE, &mut width, 100.0); // he paused, but it's still playing
        assert_eq!(l.current.as_ref().unwrap().text, "two 3");
        l.tick(now + 3 * PAUSE, Mode::Thinking);
        l.word("4", &[], now + 4 * PAUSE, &mut width, 100.0);
        assert_eq!(l.current.as_ref().unwrap().text, "4");
    }

    #[test]
    fn the_last_line_lingers_then_goes() {
        let now = Instant::now();
        let mut l = Lines::default();
        l.word("Hi.", &[], now, &mut width, 100.0);
        l.tick(now + LINGER / 2, Mode::Idle);
        assert!(l.current.is_some());
        l.tick(now + LINGER, Mode::Idle);
        assert!(l.current.is_none());
        assert_eq!(l.leaving.as_ref().unwrap().1, 0.0);
    }

    #[test]
    fn your_words_give_way_to_his() {
        let now = Instant::now();
        let mut l = Lines::default();
        l.user(Some("what is the weather like in paris"), now, &mut width, 100.0);
        assert_eq!(l.current.as_ref().unwrap().text, "…in paris");
        l.tick(now + LINGER * 2, Mode::Thinking); // he's thinking: it stays
        assert!(l.current.is_some());
        l.word("Sure.", &[], now, &mut width, 100.0);
        assert_eq!(l.current.as_ref().unwrap().who, Who::Harold);
        l.tick(now, Mode::Listening); // you talk again: his line goes
        assert!(l.current.is_none());
    }
}
