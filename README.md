# Support message tagging and reply drafts

This project uses Gemini Decision 1 to tag 200 English or Hinglish support
messages into eight intents, then drafts replies for 10 selected messages
using the reply policy in `reply_policy.txt`. It reports token use and the
estimated cost per 1,000 messages.

## Folder layout

- `run.py` - tagging, draft selection, reply checks, caching, and reporting.
- `reply_policy.txt` - drafting rules included in each text-model prompt.
- `support_messages_200.csv` - input data; `message_id` and `message` are read.
- `output/tagged_replies.csv` - message ID, intent, and selected draft replies.
- `output/details.csv` - message-level tags, confidence, review flags, and drafts.
- `output/run_report.txt` - intent counts, API errors, token totals, and cost math.
- `api_cache.json` - successful API results, cached per step and message ID.
- `requirements.txt` - the Python package dependencies.
- `.env.example` - example API key setting; copy this to `.env`.
- `.gitignore` - excludes the API key, cache, and generated output.

## Setup and run (Windows PowerShell)

From the project folder:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and replace the example value with your `GEMINI_API_KEY`, then run:

```powershell
python run.py
```

To override the one-second delay between API calls:

```powershell
python run.py --sleep 2
```

Set text-model input/output prices in `run.py` to calculate drafting costs. The
script creates `output/` and `api_cache.json`. On rerun, successful calls are
reused from the cache, so only missing calls are repeated after an interruption
or rate limit. LLM answers can vary slightly between runs; a cached answer
remains unchanged unless its call was not successfully saved.

## What I could not do / known limits

- I labeled my own 40 templates to test, so accuracy is against my reading of
  the intents, not the company's labels.
- Ambiguous messages such as money debited but no course access depend on
  tie-break choices.
- The 200 messages are only about 40 distinct templates, so results may not
  carry over to real messy traffic.

## Future work (not built)

An input-conversion model, small and trained only on past support messages,
could normalize spelling and phrasing (for example Hinglish variants) into a
clean form before tagging. This is only an idea and is not implemented.
