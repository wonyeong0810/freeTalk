"""Render the analysis as a Korean Markdown report."""

from __future__ import annotations

from typing import Any

from .grammar import ERROR_TYPES, ERROR_TYPES_KO


def ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def _fmt(v: Any, unit: str = "") -> str:
    return "-" if v is None else f"{v}{unit}"


def _delta(cur: Any, prev: Any, higher_is_better: bool) -> str:
    if cur is None or prev is None:
        return ""
    d = round(cur - prev, 2)
    if d == 0:
        return " (변화 없음)"
    better = (d > 0) == higher_is_better
    return f" ({'+' if d > 0 else ''}{d}, {'좋아짐' if better else '나빠짐'})"


def render(a: dict[str, Any]) -> str:
    if a["session"].get("language") == "ko":
        return render_en(a)
    f = a["fluency"]
    acc = a["accuracy"]
    prev = a.get("previous") or {}
    pf = prev.get("fluency", {})
    pa = prev.get("accuracy", {})
    pr = a.get("pronunciation") or {}
    pp = prev.get("pronunciation") or {}
    s = a.get("summary") or {}
    out: list[str] = []
    w = out.append

    w(f"# 영어 회화 피드백 ({a['session']['started_at'][:16].replace('T', ' ')})\n")
    w(f"- 주제: {a['session']['topic']}  ·  난이도: {a['session']['level']}")
    w(f"- 대화 시간: {ts(a['session']['duration_s'])}  ·  내 발화 {acc['utterances']}개, {f['words']}단어\n")

    ex = a.get("exam")
    if ex:
        w(f"## {ex['label']} 예상 점수\n")
        if ex.get("error"):
            w(f"점수를 계산하지 못했어요: {ex['error']}\n")
        else:
            level = f" (Level {ex['level']})" if ex.get("level") else ""
            w(f"**{ex['overall']}{level}**  ·  {ex['scale']}. 녹음으로 추정한 참고용 점수예요.\n")
            for c in ex["criteria"]:
                w(f"- **{c['name']}** {c['score']}: {c['comment_ko']}")
            w("")
            for tip in ex.get("advice_ko", []):
                w(f"- {tip}")
            w("")
        w("### 문항별\n")
        for q in ex["questions"]:
            acc_txt = f" · 정확도 {q['accuracy_pct']}%" if "accuracy_pct" in q else ""
            w(f"**[{q['part']}] {q['question']}**  ({q['spoken_s']}초 / {q['limit_s']:g}초{acc_txt})\n")
            w(f"> {q['answer'] or '(답변 없음)'}\n")
            if q.get("comment_ko"):
                w(q["comment_ko"] + "\n")
            if q.get("better_answer"):
                w(f"→ 예시 답변: {q['better_answer']}\n")

    if s.get("overall_ko"):
        w("## 한눈에 보기\n")
        w(s["overall_ko"] + "\n")

    w("## 지표\n")
    w("| 구분 | 지표 | 이번 세션 | 참고 |")
    w("|---|---|---|---|")
    w(f"| 정확성 | 오류 없는 발화 비율 | {_fmt(acc['error_free_ratio_pct'], '%')}{_delta(acc['error_free_ratio_pct'], pa.get('error_free_ratio_pct'), True)} | |")
    w(f"| 정확성 | 100단어당 오류 | {_fmt(acc['errors_per_100_words'])}{_delta(acc['errors_per_100_words'], pa.get('errors_per_100_words'), False)} | 중요 오류 {acc['major_errors']}개 |")
    w(f"| 유창성 | 말 속도 | {_fmt(f['wpm'], ' WPM')}{_delta(f['wpm'], pf.get('wpm'), True)} | 쉼 포함 |")
    w(f"| 유창성 | 조음 속도 | {_fmt(f['articulation_wpm'], ' WPM')} | 쉼 제외 |")
    w(f"| 유창성 | 평균 연속 발화 길이 | {_fmt(f['mean_length_of_run'], '단어')}{_delta(f['mean_length_of_run'], pf.get('mean_length_of_run'), True)} | 쉬지 않고 이어 말한 단어 수 |")
    w(f"| 유창성 | 문장 중간 쉼 | {f['mid_clause_pauses']}회 (평균 {_fmt(f['mid_clause_pause_mean_s'], '초')}) | 단어·문법을 찾느라 멈춘 지점 |")
    w(f"| 유창성 | 1초 이상 긴 쉼 | {f['long_pauses']}회{_delta(f['long_pauses'], pf.get('long_pauses'), False)} | |")
    w(f"| 유창성 | 필러 (um, uh…) | {f['fillers']}회, 100단어당 {_fmt(f['fillers_per_100'])}{_delta(f['fillers_per_100'], pf.get('fillers_per_100'), False)} | |")
    w(f"| 유창성 | 반복 / 끊긴 단어 | {f['repetitions']}회 / {f['fragments']}회 | |")
    w(f"| 어휘 | 서로 다른 단어 수 | {f['unique_words']}개 | |")
    w(f"| 어휘 | 어휘 다양도 (MATTR) | {_fmt(f['mattr'])}{_delta(f['mattr'], pf.get('mattr'), True)} | 0~1, 높을수록 다양 |")
    if pr.get("scored_words"):
        w(f"| 발음 | 헷갈리는 소리 없이 말한 단어 | {_fmt(pr['clear_ratio_pct'], '%')}{_delta(pr['clear_ratio_pct'], pp.get('clear_ratio_pct'), True)} | {pr['scored_words']}단어 확인 |")
    w(f"| 반응 | AI 말이 끝난 뒤 말 시작까지 | 평균 {_fmt(f['response_latency_mean_s'], '초')} | |")
    w("")
    if s.get("fluency_comment_ko"):
        w(s["fluency_comment_ko"] + "\n")

    if s.get("priorities_ko"):
        w("## 가장 먼저 고칠 3가지\n")
        for i, p in enumerate(s["priorities_ko"][:3], 1):
            w(f"{i}. {p}")
        w("")

    with_errors = [g for g in a["grammar"] if g["errors"]]
    w(f"## 문법 오류 ({sum(len(g['errors']) for g in with_errors)}개)\n")
    failed = [g for g in a["grammar"] if g.get("failed")]
    if failed:
        w(f"> ⚠️ 발화 {len(failed)}개는 분석하지 못했습니다 (LLM 응답 오류). 다시 분석하면 재시도합니다.\n")
    if not with_errors and not failed:
        w("발견된 문법 오류가 없습니다.\n")
    for g in with_errors:
        w(f"**[{ts(g['start'])}]** {g['original']}")
        for e in g["errors"]:
            flag = " ⚠️ 음성 인식 불확실, 녹음으로 확인 필요" if e["uncertain"] else ""
            sev = "중요" if e["severity"] == "major" else "가벼움"
            w(f"- `{e['span']}` → `{e['correction']}` · {ERROR_TYPES.get(e['type'], e['type'])} · {sev}{flag}")
            if e["explanation_ko"]:
                w(f"  - {e['explanation_ko']}")
        w(f"- 고친 문장: {g['corrected']}\n")

    if f["long_pause_list"]:
        w("## 막힌 지점\n")
        w("1초 이상 멈춘 곳입니다. ⏸ 위치에서 다음 말을 찾느라 멈췄습니다.\n")
        for p in f["long_pause_list"][:10]:
            kind = "문장 중간" if p["kind"] == "mid_clause" else "문장 사이"
            w(f"- [{ts(p['t'])}] …{p['before']} ⏸ **{p['duration']}초** {p['after']}… ({kind})")
        w("")

    if pr.get("scored_words"):
        w("## 발음\n")
        w("한국어 화자가 자주 헷갈리는 소리(r/l, f/p, v/b, th, z, 긴/짧은 모음 등)를 단어별로 확인했습니다.\n")
        if s.get("pronunciation_comment_ko"):
            w(s["pronunciation_comment_ko"] + "\n")
        if not pr["by_type"]:
            w("다른 소리로 들린 곳이 없습니다.\n")
        for g in pr["by_type"]:
            w(f"- **{g['label']}** {g['count']}회: {', '.join(g['words'][:8])}")
            if g["tip"]:
                w(f"  - {g['tip']}")
        w("")
    elif pr.get("error"):
        w("## 발음\n")
        w(f"발음 확인을 하지 못했습니다: {pr['error']}\n")

    stumbles = f["repetition_list"] or f["fragment_list"] or any(g["self_corrections"] for g in a["grammar"])
    if stumbles or f["filler_breakdown"]:
        w("## 버벅인 부분\n")
        if f["filler_breakdown"]:
            w("- 필러: " + ", ".join(f"{k} {v}회" for k, v in f["filler_breakdown"].items()))
        if f["repetition_list"]:
            w("- 반복: " + ", ".join(f"\"{r['text']}\"" for r in f["repetition_list"][:10]))
        corrections = [c for g in a["grammar"] for c in g["self_corrections"]]
        if corrections:
            w("- 말하다 고친 부분 (스스로 고친 건 좋은 신호예요): " + ", ".join(f"\"{c}\"" for c in corrections[:10]))
        w("")

    natural = [g for g in a["grammar"] if g["natural_alternative"]]
    if natural:
        w("## 더 자연스러운 표현\n")
        for g in natural[:12]:
            w(f"- [{ts(g['start'])}] {g['corrected']}\n  → **{g['natural_alternative']}**")
        w("")

    if s.get("strengths_ko"):
        w("## 잘한 점\n")
        for x in s["strengths_ko"]:
            w(f"- {x}")
        w("")

    practice = [g for g in a["grammar"] if g["errors"] or g["natural_alternative"]][:5]
    if practice:
        w("## 다시 말해보기\n")
        w("아래 문장을 소리 내어 말해 보세요.\n")
        for g in practice:
            w(f"- {g['natural_alternative'] or g['corrected']}")
        w("")

    return "\n".join(out)


def _delta_en(cur: Any, prev: Any, higher_is_better: bool) -> str:
    if cur is None or prev is None:
        return ""
    d = round(cur - prev, 2)
    if d == 0:
        return " (no change)"
    better = (d > 0) == higher_is_better
    return f" ({'+' if d > 0 else ''}{d}, {'better' if better else 'worse'})"


def render_en(a: dict[str, Any]) -> str:
    """English report for learners of Korean."""
    f = a["fluency"]
    acc = a["accuracy"]
    prev = a.get("previous") or {}
    pf, pa = prev.get("fluency", {}), prev.get("accuracy", {})
    s = a.get("summary") or {}
    out: list[str] = []
    w = out.append

    w(f"# Korean conversation feedback ({a['session']['started_at'][:16].replace('T', ' ')})\n")
    w(f"- Topic: {a['session']['topic']}  ·  Level: {a['session']['level']}")
    w(f"- Duration: {ts(a['session']['duration_s'])}  ·  {acc['utterances']} turns, {f['words']} words\n")
    if s.get("overall_ko"):
        w("## Overview\n")
        w(s["overall_ko"] + "\n")

    w("## Numbers\n")
    w("| Area | Measure | This session | Note |")
    w("|---|---|---|---|")
    w(f"| Accuracy | Turns without errors | {_fmt(acc['error_free_ratio_pct'], '%')}{_delta_en(acc['error_free_ratio_pct'], pa.get('error_free_ratio_pct'), True)} | |")
    w(f"| Accuracy | Errors per 100 words | {_fmt(acc['errors_per_100_words'])}{_delta_en(acc['errors_per_100_words'], pa.get('errors_per_100_words'), False)} | {acc['major_errors']} major |")
    w(f"| Fluency | Speaking speed | {_fmt(f.get('spm'), ' syllables/min')}{_delta_en(f.get('spm'), pf.get('spm'), True)} | natives: about 250-350 |")
    w(f"| Fluency | Words between pauses | {_fmt(f['mean_length_of_run'])}{_delta_en(f['mean_length_of_run'], pf.get('mean_length_of_run'), True)} | |")
    w(f"| Fluency | Pauses over 1 s | {f['long_pauses']}{_delta_en(f['long_pauses'], pf.get('long_pauses'), False)} | |")
    w(f"| Fluency | Fillers (음, 어…) | {f['fillers']}, {_fmt(f['fillers_per_100'])} per 100 words | |")
    w(f"| Fluency | Repetitions / cut-off words | {f['repetitions']} / {f['fragments']} | |")
    w(f"| Response | Time to start answering | {_fmt(f['response_latency_mean_s'], ' s')} on average | |")
    w("")
    if s.get("fluency_comment_ko"):
        w(s["fluency_comment_ko"] + "\n")

    if s.get("priorities_ko"):
        w("## Fix these first\n")
        for i, p in enumerate(s["priorities_ko"][:3], 1):
            w(f"{i}. {p}")
        w("")

    with_errors = [g for g in a["grammar"] if g["errors"]]
    w(f"## Grammar ({sum(len(g['errors']) for g in with_errors)} errors)\n")
    failed = [g for g in a["grammar"] if g.get("failed")]
    if failed:
        w(f"> ⚠️ {len(failed)} turns could not be analyzed (LLM error). Run the analysis again to retry.\n")
    if not with_errors and not failed:
        w("No grammar errors found.\n")
    for g in with_errors:
        w(f"**[{ts(g['start'])}]** {g['original']}")
        for e in g["errors"]:
            flag = " ⚠️ unclear recording, listen to check" if e["uncertain"] else ""
            w(f"- `{e['span']}` → `{e['correction']}` · {ERROR_TYPES_KO.get(e['type'], e['type'])} · {e['severity']}{flag}")
            if e["explanation_ko"]:
                w(f"  - {e['explanation_ko']}")
        w(f"- Corrected: {g['corrected']}\n")

    if f["long_pause_list"]:
        w("## Where you got stuck\n")
        for p in f["long_pause_list"][:10]:
            kind = "mid-sentence" if p["kind"] == "mid_clause" else "between sentences"
            w(f"- [{ts(p['t'])}] …{p['before']} ⏸ **{p['duration']} s** {p['after']}… ({kind})")
        w("")

    natural = [g for g in a["grammar"] if g["natural_alternative"]]
    if natural:
        w("## More natural Korean\n")
        for g in natural[:12]:
            w(f"- [{ts(g['start'])}] {g['corrected']}\n  → **{g['natural_alternative']}**")
        w("")
    if s.get("strengths_ko"):
        w("## What went well\n")
        for x in s["strengths_ko"]:
            w(f"- {x}")
        w("")
    practice = [g for g in a["grammar"] if g["errors"] or g["natural_alternative"]][:5]
    if practice:
        w("## Say it again\n")
        w("Read these out loud.\n")
        for g in practice:
            w(f"- {g['natural_alternative'] or g['corrected']}")
        w("")
    return "\n".join(out)
