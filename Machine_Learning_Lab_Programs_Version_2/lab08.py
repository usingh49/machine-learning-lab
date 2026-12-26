import re, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import (cross_val_predict,
                                     StratifiedKFold)
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

spam = """win a free prize now|free cash offer call now
claim your prize today|urgent you won a lottery
cheap loan offer apply now|win cash call this number
free ticket click the link|you won a free phone
click now to claim your cash|urgent offer ends today
free gift for you call now|lottery prize claim now"""
ham = """are you coming to class today|please send the notes
the exam is on monday|call me after the lecture
lunch at two in the canteen|i will reach home by six
the meeting is at ten|happy birthday to you
can you share the assignment|the bus is late today
thank you for your help|see you in the library"""
split = lambda s: re.split(r"[|\n]", s)
text = split(spam) + split(ham)
y = [1]*12 + [0]*12                      # 1 spam, 0 ham

def clean(s):                            # only small letters
    return re.sub(r"[^a-z ]", " ", s.lower())

vec = TfidfVectorizer(preprocessor=clean,
                      stop_words=["the", "a", "is", "to"])
print("Tokens:", vec.build_analyzer()("WIN a FREE prize!!"))
M = vec.fit_transform(text)
print("Messages, words:", M.shape)
first = pd.Series(M[0].toarray()[0],
                  vec.get_feature_names_out())
print("TF-IDF:", first[first > 0].round(2).to_dict())

cv = StratifiedKFold(6, shuffle=True, random_state=1)
print("Model               class  precision  recall   F1")
for m in (MultinomialNB(), LogisticRegression()):
    p = cross_val_predict(make_pipeline(vec, m),
                          text, y, cv=cv)
    P, R, F, _ = precision_recall_fscore_support(
        y, p, average=None)
    for c, name in enumerate(["ham", "spam"]):
        print(f"{type(m).__name__:20s}{name:5s}{P[c]:9.2f}"
              f"{R[c]:9.2f}{F[c]:7.2f}")

model = make_pipeline(vec, MultinomialNB()).fit(text, y)
new = ["Claim your FREE phone!!", "notes of the lecture"]
print(new, "->", model.predict(new).tolist())
