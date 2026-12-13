# What is this?

A program that reads an email and tells you if it's spam.

## The problem

Your inbox gets two kinds of mail:

- **Ham** — real mail. Your friend asking about lunch, your boss sharing a report.
- **Spam** — unwanted mail. "Win a free iPhone!", "Cheap meds online", "URGENT: your account!".

You'd like a computer to read each new email and stamp it with the right
label, so the spam ones can be hidden away.

## How does the computer decide?

The honest answer: it counts and weighs words.

The program first studies thousands of emails that humans have already
labelled "ham" or "spam". It learns that words like *viagra*, *click here*,
*free* show up much more in spam, while words like *meeting*, *dinner*,
*attached* show up much more in ham. It also notices that some words like
*the* or *and* appear in nearly *every* email and are useless as evidence —
those get downweighted (this is the **TF-IDF** trick).

Then for any new email, it tots up the (weighted) words and asks:

> "Given the words I see, is this email more likely to come from the spam pile
> or the ham pile?"

That's it. No deep learning, no neural networks — just careful counting,
a bit of probability, and word reweighting. The technique has a name:
**Multinomial Naive Bayes**, fed with TF-IDF features. It's been used for
spam filtering for decades and it works surprisingly well.

## What's in this project?

- A **training program** that reads ~15,500 example emails and learns the
  word patterns. The result is a small file (`models/naive_bayes.pkl`) that
  holds what the program learned.
- A **command-line tool** to classify text from your terminal:
  `python src/predict.py "your email here"`.
- A **web app** built with Flask (a small Python web framework) — a plain
  HTML page where you paste an email and click a button.
- A set of **evaluation plots** that show how accurately the program performs
  and where it makes mistakes.

## How accurate is it?

On 3,113 emails the program had never seen during training:

- **95.05%** of all emails get the right label.
- **95.72%** of actual spam is correctly caught (recall).
- **83.85%** of emails the program calls spam really are spam (precision).
- The model's overall ranking ability (called **ROC-AUC**) is 0.9887 out of
  1.0.

In plain English: it catches almost all spam, occasionally tags something
legitimate-but-promotional as spam, and is right about 19 times out of 20.

## A note on probabilities

TF-IDF NB tends to produce *less extreme* probabilities than plain
count-based NB. A short text like "Win a free iPhone!" might get only
P(spam) ≈ 0.06 even though it's clearly spammy — there are too few words
for the evidence to overcome the prior. If you want the filter to flag
shorter inputs, lower the spam threshold (the web app has a slider; the CLI
takes `--threshold 0.3`).

## What's next?

Read [Getting started](02-getting-started.md) to run it yourself, or
[How it works](03-how-it-works.md) if you'd like the friendly explanation of
how a computer can "learn" from emails.
