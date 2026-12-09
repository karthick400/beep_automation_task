"""Tag support messages and draft a small, deterministic set of replies."""

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types

T = TypeVar("T")


# ---------------- settings ----------------
DECISION_MODEL = "gemini-decision-1"
TEXT_MODEL = "gemini-3.5-flash-lite" 
PRICE_DECISION_IN_PER_M = 0.10
PRICE_TEXT_IN_PER_M = 0.30  
PRICE_TEXT_OUT_PER_M = 2.50
CONF_THRESHOLD = 0.70
MAX_REPLY_WORDS = 60
SLEEP_SECONDS = 1.0
EXTRA_DRAFT_IDS = []

INTENTS = {
    "payment_failed": (
        "Money was debited or deducted but the payment failed, is pending, "
        "or the course was not delivered after paying."
    ),
    "refund_request": (
        "Wants money back, wants to cancel an order, bought by mistake, "
        "or asks how refunds work."
    ),
    "certificate_not_received": (
        "Certificate is missing, late, or its PDF or download link does not work, "
        "or asks when it will come."
    ),
    "login_issue": (
        "Cannot log in: OTP not arriving, password reset, user not found, "
        "login loop, or keeps getting logged out."
    ),
    "course_access": (
        "Payment is fine but the course, module, video or audio will not open, "
        "is locked, or the buyer cannot find the purchased course."
    ),
    "price_question": (
        "Asks about price, why a course costs so much, discounts, student discount, "
        "discount codes, or EMI."
    ),
    "job_guarantee_question": (
        "Asks about jobs, placement, internship, companies calling, "
        "or any guarantee after the course."
    ),
    "stop_messages": (
        "Does not want more messages: stop, unsubscribe, remove my number, stop sending."
    ),
}
QUESTION = (
    "A student sent this WhatsApp message to an ed-tech support inbox, "
    "in English or Hinglish. Which single intent best describes it?"
)

ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "support_messages_200.csv"
POLICY_PATH = ROOT / "reply_policy.txt"
CACHE_PATH = ROOT / "api_cache.json"
OUTPUT_DIR = ROOT / "output"
TAGGED_PATH = OUTPUT_DIR / "tagged_replies.csv"
DETAILS_PATH = OUTPUT_DIR / "details.csv"
REPORT_PATH = OUTPUT_DIR / "run_report.txt"
EMOJI_RANGES = (
    (0x00A9, 0x00A9),
    (0x00AE, 0x00AE),
    (0x203C, 0x2049),
    (0x2122, 0x2139),
    (0x2194, 0x21FF),
    (0x2300, 0x23FF),
    (0x2460, 0x24FF),
    (0x25A0, 0x27BF),
    (0x2B00, 0x2BFF),
    (0x1F000, 0x1FAFF),
)
RISK_WORD = re.compile(r"\b(job|placement|internship|guarantee)\b", re.IGNORECASE)
NEGATION_WORD = re.compile(
    r"\b(cannot|can't|can not|not|nahi|don't|doesn't|won't|never|no)\b",
    re.IGNORECASE,
)


def load_messages():
    """Read the input rows and check their required fields and IDs."""
    with INPUT_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"message_id", "message"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("Input CSV must contain message_id and message columns.")
        messages = [
            {"message_id": row["message_id"].strip(), "message": row["message"].strip()}
            for row in reader
        ]

    if len(messages) != 200:
        raise ValueError(f"Expected 200 messages, found {len(messages)}.")
    if any(not row["message_id"] or not row["message"] for row in messages):
        raise ValueError("Every input row must have a message_id and message.")
    ids = [row["message_id"] for row in messages]
    if len(ids) != len(set(ids)):
        raise ValueError("Input message_id values must be unique.")
    return messages


def load_cache():
    if not CACHE_PATH.exists():
        return {}
    with CACHE_PATH.open("r", encoding="utf-8") as file:
        cache = json.load(file)
    if not isinstance(cache, dict):
        raise ValueError("api_cache.json must contain a JSON object.")
    return cache


def save_cache(cache):
    temporary_path = CACHE_PATH.with_name(CACHE_PATH.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(cache, file, ensure_ascii=False, indent=2)
    os.replace(temporary_path, CACHE_PATH)


def call_with_retries(
    function: Callable[[], T], sleep_seconds: float
) -> tuple[T | None, str | None]:
    """Call one API operation up to five times, with increasing retry waits."""
    for attempt in range(5):
        try:
            result = function()
            if sleep_seconds:
                time.sleep(sleep_seconds)
            return result, None
        except Exception as error:
            if attempt == 4:
                if sleep_seconds:
                    time.sleep(sleep_seconds)
                return None, type(error).__name__
            time.sleep(15 * (attempt + 1))
    return None, "UnknownError"


def tag_message(client, message):
    result = client.decisions.create(
        model=DECISION_MODEL,
        input=message,
        questions={
            "intent": {
                "type": "choice",
                "instructions": QUESTION,
                "criteria": INTENTS,
            }
        },
    )
    answer = result.answers["intent"]
    intent = answer.choice
    if intent not in INTENTS:
        raise ValueError("Decision model returned an unknown intent.")
    return {
        "intent": intent,
        "confidence": float(answer.confidence),
        "input_tokens": int(result.usage.total_input_tokens),
    }


def has_emoji(text):
    for character in text:
        codepoint = ord(character)
        if codepoint in (0x200D, 0x20E3, 0xFE0F):
            return True
        if any(start <= codepoint <= end for start, end in EMOJI_RANGES):
            return True
    return False


def has_unnegated_promise(text):
    for match in RISK_WORD.finditer(text):
        clause_start = max(
            (text.rfind(boundary, 0, match.start()) for boundary in ".!?;\n\r"),
            default=-1,
        )
        clause_endings = [
            position
            for boundary in ".!?;\n\r"
            if (position := text.find(boundary, match.end())) != -1
        ]
        clause_end = min(clause_endings, default=len(text))
        if not NEGATION_WORD.search(text[clause_start + 1 : clause_end]):
            return True
    return False


def check_reply(text, intent):
    failures = []
    if not text.strip():
       failures.append("Reply is empty.")
    word_count = len(text.split())
    if word_count > MAX_REPLY_WORDS:
        failures.append(
            f"Reply has {word_count} words; maximum is {MAX_REPLY_WORDS}."
        )
    if has_emoji(text):
        failures.append("Reply contains an emoji.")
    if has_unnegated_promise(text):
        failures.append(
            "Reply mentions job, placement, internship, or guarantee without a negation."
        )
    if intent == "stop_messages" and ("\n" in text or "\r" in text):
        failures.append("A stop_messages reply must be a single line.")
    return failures


def generate_reply(client, policy, message, intent, previous_failures):
    prompt = (
        "Draft a polite customer support reply using ONLY the policy below. "
        f"Maximum {MAX_REPLY_WORDS} words. No emojis. No placeholders like [Name]. "
        "Do not invent prices, timelines, links or promises that are not in the policy. "
        "Reply in Hinglish if the customer wrote in Hinglish, otherwise English. "
        "Return the reply text only: no quotes, labels or markdown.\n\n"
        f"Reply policy:\n{policy}\n\n"
        f"Tagged intent: {intent}\n"
        f"Customer message: {message}\n"
    )
    if previous_failures:
        prompt += (
            "\nThe previous draft failed these checks: "
            + "; ".join(previous_failures)
            + " Revise it so it passes all checks."
        )
    result = client.models.generate_content(
        model=TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    usage = result.usage_metadata
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    output_tokens += int(getattr(usage, "thoughts_token_count", 0) or 0)
    return result.text or "", input_tokens, output_tokens


def choose_drafts(messages, rows_by_id):
    chosen = []
    for intent in INTENTS:
        representative = next(
            (
                row["message_id"]
                for row in messages
                if rows_by_id[row["message_id"]]["intent"] == intent
            ),
            None,
        )
        if representative is not None:
            chosen.append(representative)

    if EXTRA_DRAFT_IDS:
        if len(EXTRA_DRAFT_IDS) != 2 or len(set(EXTRA_DRAFT_IDS)) != 2:
            raise ValueError("EXTRA_DRAFT_IDS must contain exactly two unique IDs.")
        if any(message_id not in rows_by_id for message_id in EXTRA_DRAFT_IDS):
            raise ValueError("Every EXTRA_DRAFT_IDS value must exist in the input CSV.")
        if any(message_id in chosen for message_id in EXTRA_DRAFT_IDS):
            raise ValueError("EXTRA_DRAFT_IDS cannot duplicate an intent representative.")
        chosen.extend(EXTRA_DRAFT_IDS)
    else:
        remaining = [
            row
            for row in messages
            if row["message_id"] not in chosen
            and rows_by_id[row["message_id"]]["intent"] in INTENTS
        ]
        remaining.sort(
            key=lambda row: (
                rows_by_id[row["message_id"]]["confidence"],
                messages.index(row),
            )
        )
        chosen.extend(row["message_id"] for row in remaining[:2])
    return chosen


def draft_replies(client, policy, messages, rows_by_id, cache, sleep_seconds):
    draft_ids = choose_drafts(messages, rows_by_id)
    errors = []

    for message_id in draft_ids:
        row = rows_by_id[message_id]
        cache_key = f"draft|{message_id}"
        cached = cache.get(cache_key)
        if cached is None:
            cached = {
                "text": "",
                "attempts": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            }
        api_failed = False

        while cached["attempts"] < 3:
            failures = (
                check_reply(cached["text"], row["intent"])
                if cached["attempts"]
                else []
            )
            if cached["attempts"] and not failures:
                break

            result, error_name = call_with_retries(
                lambda: generate_reply(
                    client,
                    policy,
                    row["message"],
                    row["intent"],
                    failures,
                ),
                sleep_seconds,
            )
            if error_name or result is None:
                errors.append(f"draft|{message_id}")
                api_failed = True
                print(
                    f"Draft API error for {message_id} "
                    f"({error_name or 'UnknownError'})."
                )
                break

            text, input_tokens, output_tokens = result
            cached["text"] = text
            cached["attempts"] += 1
            cached["input_tokens"] += input_tokens
            cached["output_tokens"] += output_tokens
            cache[cache_key] = cached
            save_cache(cache)

            failures = check_reply(text, row["intent"])
            if not failures:
                break

        row["draft_reply"] = cached["text"]
        final_failures = check_reply(cached["text"], row["intent"])
        if final_failures and (cached["attempts"] >= 3 or api_failed):
            row["check_failed"] = "yes"
            row["check_reason"] = "; ".join(final_failures)
    return draft_ids, errors


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_usd(amount):
    return f"${amount:.8f}"


def format_token_price(price):
    return "not set" if price is None else f"${price:.2f}"


def write_report(messages, rows_by_id, draft_ids, cache, api_errors):
    intent_counts = {intent: 0 for intent in INTENTS}
    review_count = 0
    for row in rows_by_id.values():
        if row["intent"] in intent_counts:
            intent_counts[row["intent"]] += 1
        if row["review"] == "yes":
            review_count += 1

    decision_tokens = sum(
        int(cache.get(f"tag|{row['message_id']}", {}).get("input_tokens", 0))
        for row in messages
    )
    drafted = [
        cache[f"draft|{message_id}"]
        for message_id in draft_ids
        if f"draft|{message_id}" in cache
    ]
    text_input_tokens = sum(item["input_tokens"] for item in drafted)
    text_output_tokens = sum(item["output_tokens"] for item in drafted)
    failed_drafts = sum(
        rows_by_id[message_id]["check_failed"] == "yes" for message_id in draft_ids
    )

    average_decision_input = decision_tokens / len(messages)
    tagging_cost_per_1000 = (
        average_decision_input * PRICE_DECISION_IN_PER_M / 1_000_000 * 1_000
    )

    lines = [
        "Support message tagging and reply drafting run report",
        "",
        "Intent counts:",
    ]
    lines.extend(f"  {intent}: {count}" for intent, count in intent_counts.items())
    lines.extend(
        [
            f"Messages flagged for review: {review_count}",
            f"Drafts that failed checks after all attempts: {failed_drafts}",
            f"API errors after retries: {len(api_errors)}",
            "",
            "Tokens by model (successful API responses, including cached responses):",
            f"  {DECISION_MODEL}: input={decision_tokens}, output=not billed",
            (
                f"  {TEXT_MODEL}: input={text_input_tokens}, "
                f"output={text_output_tokens} (candidates plus thoughts)"
            ),
            "",
            "Cost calculation:",
            (
                f"  Rates per 1,000,000 tokens: {DECISION_MODEL} input="
                f"${PRICE_DECISION_IN_PER_M:.2f}, output=not billed; "
                f"{TEXT_MODEL} input={format_token_price(PRICE_TEXT_IN_PER_M)}, "
                f"output={format_token_price(PRICE_TEXT_OUT_PER_M)}"
            ),
            (
                f"  Tagging average input tokens/message = {decision_tokens} / "
                f"{len(messages)} = {average_decision_input:.2f}"
            ),
            (
                f"  Tagging cost per 1,000 = {average_decision_input:.2f} x "
                f"${PRICE_DECISION_IN_PER_M:.2f} / 1,000,000 x 1,000 "
                f"= {format_usd(tagging_cost_per_1000)}"
            ),
        ]
    )

    if drafted:
        average_text_input = text_input_tokens / len(drafted)
        average_text_output = text_output_tokens / len(drafted)
        lines.extend(
            [
                (
                    f"  Draft average tokens/message = input {average_text_input:.2f}, "
                    f"output {average_text_output:.2f} ({len(drafted)} drafted messages)"
                ),
            ]
        )
        if PRICE_TEXT_IN_PER_M is None or PRICE_TEXT_OUT_PER_M is None:
            lines.extend(
                [
                    "  Drafting cost per drafted message: set price in run.py",
                    "  Drafting total if all 200 messages got a draft: set price in run.py",
                    "  Drafting cost per 1,000 messages: set price in run.py",
                    "  Total cost per 1,000 including a draft for every message: "
                    "set price in run.py",
                ]
            )
        else:
            drafting_cost = (
                average_text_input * PRICE_TEXT_IN_PER_M
                + average_text_output * PRICE_TEXT_OUT_PER_M
            ) / 1_000_000
            lines.extend(
                [
                    (
                        f"  Drafting cost per drafted message = "
                        f"({average_text_input:.2f} x ${PRICE_TEXT_IN_PER_M:.2f} + "
                        f"{average_text_output:.2f} x ${PRICE_TEXT_OUT_PER_M:.2f}) "
                        f"/ 1,000,000 = {format_usd(drafting_cost)}"
                    ),
                    (
                        "  Drafting total if all 200 messages got a draft = "
                        f"{format_usd(drafting_cost * len(messages))}"
                    ),
                    (
                        f"  Drafting cost per 1,000 messages = "
                        f"{format_usd(drafting_cost * 1_000)}"
                    ),
                    (
                        "  Total cost per 1,000 including a draft for every message = "
                        f"{format_usd(tagging_cost_per_1000 + drafting_cost * 1_000)}"
                    ),
                ]
            )
    else:
        lines.append("  Draft average tokens/message = input 0, output 0 (0 drafts)")
        if PRICE_TEXT_IN_PER_M is None or PRICE_TEXT_OUT_PER_M is None:
            lines.extend(
                [
                    "  Drafting cost: set price in run.py",
                    "  Drafting total if all 200 messages got a draft: set price in run.py",
                    "  Drafting cost per 1,000 messages: set price in run.py",
                ]
            )
        else:
            lines.append("  No successful drafts; text-model costs cannot be calculated.")

    with REPORT_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sleep",
        type=float,
        default=SLEEP_SECONDS,
        help="seconds to wait between API calls (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.sleep < 0:
        parser.error("--sleep must be zero or greater.")

    load_dotenv(ROOT / ".env")
    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is missing. Add it to the .env file.")

    messages = load_messages()
    policy = POLICY_PATH.read_text(encoding="utf-8-sig")
    cache = load_cache()
    if not CACHE_PATH.exists():
        save_cache(cache)
    client = genai.Client(http_options={"api_version": "v1beta"})
    rows_by_id = {}
    api_errors = []

    for index, message_row in enumerate(messages, start=1):
        message_id = message_row["message_id"]
        cache_key = f"tag|{message_id}"
        cached = cache.get(cache_key)
        if cached is None:
            result, error_name = call_with_retries(
                lambda: tag_message(client, message_row["message"]),
                args.sleep,
            )
            if error_name or result is None:
                api_errors.append(cache_key)
                print(
                    f"Tag API error for {message_id} "
                    f"({error_name or 'UnknownError'})."
                )
                cached = {
                    "intent": "API_ERROR",
                    "confidence": "",
                    "input_tokens": 0,
                }
            else:
                cached = result
                cache[cache_key] = cached
                save_cache(cache)
        if cached["intent"] not in INTENTS and cached["intent"] != "API_ERROR":
            raise ValueError(f"Invalid cached intent for {message_id}.")

        rows_by_id[message_id] = {
            **message_row,
            "intent": cached["intent"],
            "confidence": cached["confidence"],
            "review": (
                "yes"
                if cached["intent"] == "API_ERROR"
                or cached["confidence"] < CONF_THRESHOLD
                else "no"
            ),
            "draft_reply": "",
            "check_failed": "",
            "check_reason": "",
        }
        if index % 20 == 0:
            print(f"Tagging progress: {index}/200 messages.")

    draft_ids, draft_errors = draft_replies(
        client, policy, messages, rows_by_id, cache, args.sleep
    )
    api_errors.extend(draft_errors)

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_rows = [rows_by_id[row["message_id"]] for row in messages]
    write_csv(
        TAGGED_PATH,
        ["message_id", "intent", "draft_reply"],
        [
            {
                "message_id": row["message_id"],
                "intent": row["intent"],
                "draft_reply": row["draft_reply"],
            }
            for row in output_rows
        ],
    )
    write_csv(
        DETAILS_PATH,
        [
            "message_id",
            "message",
            "intent",
            "confidence",
            "review",
            "draft_reply",
            "check_failed",
            "check_reason",
        ],
        output_rows,
    )
    write_report(messages, rows_by_id, draft_ids, cache, api_errors)
    print(f"Finished. Outputs are in {OUTPUT_DIR}.")


if __name__ == "__main__":
    main()
