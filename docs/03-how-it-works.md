# How it works (the friendly version)

This page explains how the program decides whether an email is spam, without
any math. If you want the formulas, see
[Algorithm deep dive](05-algorithm-deep-dive.md).

## Step 1: Words are clues

Imagine you read 100 spam emails and 100 normal emails, then made two stacks
of words: words that appeared in spam, words that appeared in ham. You'd
quickly notice patterns:

| Word | Mostly appears in... |
|---|---|
| viagra | spam |
| click | spam |
| free | spam (but also some legit promotions) |
| meeting | ham |
| attached | ham |
| dinner | ham |

Each word is a small clue. No single word is a perfect tell — "free" appears
in legitimate office emails too — but lots of small clues add up.

## Step 2: Some clues are sharper than others

Words like *the*, *and*, *to*, *a* appear in **every** email. They contribute
lots of arithmetic but no real signal. Meanwhile words like *viagra* or
*kaminski* appear in only a handful of emails — when they do show up, they're
strong evidence one way or the other.

We'd like the rare-but-distinctive words to count for more, and the
everywhere-words to count for less. That's the job of **TF-IDF**.

- **TF (Term Frequency)** — how often a word appears in *this* email.
- **IDF (Inverse Document Frequency)** — how rare the word is across the
  *whole* dataset. A word that appears in 5 out of 12,000 training emails
  has high IDF; a word that appears in 11,000 of them has low IDF.

A word's TF-IDF "weight" is just `TF × IDF`. Big when the word shows up a
lot in this email *and* is rare in the corpus overall.

## Step 3: Count, don't memorize

The program doesn't memorize emails. It just adds up TF-IDF weights per
class. After studying our 12,450 training emails, it has two giant tables:

- "How much TF-IDF weight does each word contribute to the spam pile?"
- "How much TF-IDF weight does each word contribute to the ham pile?"

(The plain count-based version of Naive Bayes uses raw counts here. We use
TF-IDF weights because they downweight noisy stop-words and put more emphasis
on discriminative tokens.)

## Step 4: Convert weights into probabilities

The program now knows: *if I'm reading a spam email, what fraction of all the
TF-IDF weight is "viagra"?* That's a probability. It computes one for every
word and both categories. Now it has two big lookup tables:

- One for spam: "the chance of seeing each word, given the email is spam"
- One for ham:  "the chance of seeing each word, given the email is ham"

## Step 5: A new email arrives

The program splits the email into individual words. For each word it:

1. Computes the word's TF-IDF weight in this email.
2. Looks up the spam log-probability and the ham log-probability.
3. Adds `weight × log_probability` to the score for each class.

```
Spam score = log P(spam) + Σ weight(w) × log P(w | spam)
Ham score  = log P(ham)  + Σ weight(w) × log P(w | ham)
```

Whichever score is higher wins.

(Why log-space? Multiplying lots of tiny probabilities together gives a
number so small the computer rounds it to zero. So the program adds the
*logarithms* of the probabilities instead of multiplying — same answer, no
overflow. That's why the code calls `math.log(...)` everywhere.)

## Step 6: Tilt by the prior

There's one more piece. Even before reading the email, you have a prior
expectation: most email is ham. In our training data, ~78% is ham and ~22%
is spam. So the spam score starts with a small handicap — it has to *overcome*
the prior expectation that the email is probably ham.

This is **Bayes' rule** in a nutshell:

> What's the chance this email is spam, given the words it contains?
>
> = (probability spam emails contain these words) × (probability any email is spam)

## Step 7: One small fix — Laplace smoothing

What if a word in the new email never showed up in any spam during training?
Its spam probability would be zero, and zero times anything is zero. Suddenly
the entire spam score collapses just because one rare word — say "platypus" —
happened to appear.

The fix is **Laplace smoothing**: pretend every word in our vocabulary
appeared at least once in every category. It's a tiny lie that keeps the math
well-behaved for words we've never seen before. Some textbooks call this
"add-one smoothing".

## Why is this called "Naive" Bayes?

Because we pretend each word is independent of the others — that the chance
of seeing "free" doesn't affect the chance of seeing "iphone". That's
obviously not true (those two words travel together in real spam), but the
assumption makes the math tractable and works astonishingly well in practice.

## What you actually see

When you paste an email into the web app, here's what happens behind the
scenes:

1. The text is lowercased and split into words.
2. Each word's TF-IDF weight is computed using the IDF values learned at
   training time.
3. The program adds up `weight × log P(word | class)` for each class.
4. Whichever score is higher wins; the score difference becomes the
   confidence number, which gets rendered as a percentage.

That's it. No magic, no neural network, no AI in the Hollywood sense — just a
careful weighting machine.

## Where to go next

- [Codebase walkthrough](04-codebase-walkthrough.md) — see exactly which file
  and which function does each step above.
- [Algorithm deep dive](05-algorithm-deep-dive.md) — the actual math, with
  formulas.
