# Glossary

Plain-English definitions of every term used in this project.

**Algorithm**
A precise recipe for solving a problem. Naive Bayes is one algorithm for
classification.

**Bag of words**
A way of representing text where you only care about which words appear and
how often, ignoring word order. "the cat sat" and "sat the cat" are the same
in a bag-of-words model.

**Bayes' rule**
A mathematical formula that flips conditional probabilities. We have
`P(words given spam)` from training data, but we want `P(spam given words)`
to classify a new email. Bayes' rule converts one to the other.

**Classifier**
A program that assigns inputs to categories. Spam detection is a binary
classifier (ham vs spam).

**Confusion matrix**
A 2×2 table showing how often the classifier got each combination right or
wrong: TP / FP / FN / TN.

**Conditional probability**
The probability of one thing happening given that another has already
happened. `P(rain given cloudy)` is the chance of rain when it's cloudy.

**Dataset**
The collection of labelled examples we train and test on. Ours is 15,563
emails.

**Deduplication**
Removing exact duplicates from the dataset. We do this across the three
source CSVs because the two Enron-derived files contain overlapping rows.

**df / Document frequency**
The number of training documents that contain a given word. Used to compute
IDF.

**Encoding**
How a text file represents characters as bytes. UTF-8 covers most text;
`spam.csv` uses latin-1 (an older Western European encoding).

**Feature**
A measurable property of the input. In this project the features are
TF-IDF weights for each word.

**False positive (FP)**
A ham email wrongly labelled spam — the worst kind of mistake for an inbox
filter, because the user would miss a real message.

**False negative (FN)**
A spam email wrongly labelled ham — annoying but recoverable.

**Flask**
A small Python web framework. `src/app.py` uses it to serve the HTML page
and a `/classify` JSON endpoint that the browser calls.

**Ham**
Spam-filter slang for "not spam" — i.e., legitimate email.

**Hyperparameter**
A model setting that's chosen by you, not learned from data. `alpha` (the
Laplace smoothing strength) is a hyperparameter, as are `sublinear_tf` and
`smooth_idf`.

**IDF / Inverse Document Frequency**
A weighting scheme that downweights words appearing in many documents.
Smoothed form: `idf(w) = log((N+1)/(df(w)+1)) + 1`. The rarer a word, the
higher its IDF, the more weight it gets in the final TF-IDF score.

**Independence assumption**
The "naive" part of Naive Bayes: pretending each word's probability is
independent of every other word's. Not true in real text, but the algorithm
still works well.

**Label**
The correct answer for a training example. Here, 0 (ham) or 1 (spam).

**Laplace smoothing**
The trick of adding 1 to every (pseudo-)count before computing
probabilities, to avoid zero probabilities for words we haven't seen
before. Also called "add-one smoothing".

**Log probability**
The logarithm of a probability. Used because multiplying many small
probabilities together causes underflow; adding their logs is numerically
safe.

**Log-sum-exp**
A numerically stable way to compute `log(Σ exp(xᵢ))`. Used to convert
log-scores back into normalized probabilities.

**Model**
The thing produced by training. Ours is a `NaiveBayesSpamClassifier`
object holding probability tables and IDF weights.

**Multinomial Naive Bayes**
The flavor of Naive Bayes used here, suitable for word-count or
TF-IDF-weighted data.

**Naive Bayes**
A family of classifiers that apply Bayes' rule with the simplifying
assumption that features (words) are conditionally independent given the
class. "Naive" because that assumption is rarely true, but the algorithm
works well anyway.

**Normalize / Normalization**
Cleaning data into a consistent form. Our `normalize.py` unifies three
different CSV schemas into one.

**OOV (out-of-vocabulary)**
A word that wasn't seen during training. The model just skips them.

**Pickle**
Python's standard library for serializing objects to a file. We pickle the
trained model so we can load it without retraining.

**Precision**
TP / (TP + FP) — of the things you called spam, what fraction really are.
Higher precision means fewer legit emails filtered.

**Prior**
The probability of a class before looking at any features. Here ~78% ham,
~22% spam.

**Probability**
A number between 0 and 1 expressing how likely something is. 0 means it
won't happen, 1 means it will, 0.5 is a coin flip.

**Recall**
TP / (TP + FN) — of all actual spam, what fraction you caught.

**Reproducibility**
Being able to get the same result on a re-run. We pin a random seed (42) so
the train/test split is the same every time.

**ROC curve / ROC-AUC**
Receiver Operating Characteristic. A curve showing true-positive rate vs
false-positive rate as the threshold sweeps. The area under (AUC)
summarizes ranking quality — 0.5 is random, 1.0 is perfect.

**Seed**
A starting number for a random number generator. Same seed → same shuffle.

**Smoothing**
Any technique that adjusts raw probability estimates to be more
well-behaved. Laplace smoothing is one example; smoothed IDF is another.

**Spam**
Unsolicited bulk email, typically commercial.

**Stratified split**
A train/test split that preserves class proportions. We don't do this
explicitly — our shuffle is large enough that the unstratified split ends
up balanced anyway.

**Sublinear TF**
A TF variant that uses `1 + log(count)` instead of raw `count`. Reduces
the influence of words that appear many times in a single document.

**Test set**
Held-out data the model never saw during training. Used to estimate
real-world accuracy.

**TF / Term Frequency**
How often a word appears in a given document. We use the *sublinear* form
`1 + log(count)` rather than the raw count.

**TF-IDF**
**T**erm **F**requency × **I**nverse **D**ocument **F**requency. A
weighting scheme: rare-but-distinctive words get high weight, common
everywhere-words get low weight. We feed TF-IDF weights into Naive Bayes
in place of raw counts.

**Threshold**
The cutoff for the spam probability above which we call something spam.
Default 0.5; raising it makes the filter more cautious. Lower for
TF-IDF NB if you want short snippets flagged.

**Tokenize**
Split text into words (or other small units). Our tokenizer lowercases and
keeps alphanumerics + apostrophes.

**Training set**
The data the model learns from.

**True positive (TP)**
Correctly identified spam.

**True negative (TN)**
Correctly identified ham.

**Vocabulary**
The set of all distinct tokens seen during training. Our vocab has ~66K
words.

**Virtualenv**
An isolated Python environment, so installing libraries for one project
doesn't affect others.
