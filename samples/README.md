# Sample test emails

Nine `.txt` fixtures for the upload feature. Every score below was measured
against the shipped `models/naive_bayes.pkl` at threshold `0.5`. Your
numbers may shift slightly if you retrain.

## Clearly spam (P ≈ 1.00)

| File | P(spam) |
|---|---|
| `spam_iphone_prize.txt` | 1.0000 |
| `spam_pharmacy.txt` | 1.0000 |
| `spam_phishing.txt` | 1.0000 |

## Clearly ham (P < 0.01)

| File | P(spam) |
|---|---|
| `ham_work_meeting.txt` | 0.0000 |
| `ham_personal.txt` | 0.0000 |
| `ham_promotion.txt` | 0.0000 |

## Borderline

Short, ambiguous — good for playing with the threshold slider. Both flip
their verdict when you move the threshold across the range.

| File | P(spam) | Default verdict |
|---|---|---|
| `borderline_short_notice.txt` | 0.4682 | HAM (just under 0.5) |
| `borderline_account_update.txt` | 0.6057 | SPAM (just over 0.5) |

## Model gotcha — the shipping notification

| File | P(spam) | What it demonstrates |
|---|---|---|
| `ham_shipping.txt` | 1.0000 | A **realistic shipping-notification email** the model wrongly flags as spam. |

The training corpus mixes Enron business email (heavy on meetings,
reports, spreadsheets) with SMS spam (heavy on discount / order /
delivery / tracking language). Transactional shipping emails share
vocabulary with the SMS-spam side, so the model over-fits and calls them
spam. This is a real limitation of TF-IDF Naive Bayes and a useful thing
to see with your own eyes — try it, then look at the color-coded token
highlighting to see which words tripped the model.

## How to use

- **UI:** open the app (`python src/app.py`), go to the **Batch** tab,
  click the file input, pick one of these files. The verdict opens on
  the **Classify** tab with color-coded token highlighting.
- **CLI:** `cat samples/spam_iphone_prize.txt | python src/predict.py`
- **API:**
  ```bash
  curl -X POST http://127.0.0.1:5000/upload \
       -F "file=@samples/spam_iphone_prize.txt" \
       -F "threshold=0.5"
  ```
