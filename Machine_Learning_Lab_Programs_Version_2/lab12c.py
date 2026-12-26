import re
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

train = {                                 # intent: examples
 "timing": ["when is the library open", "library time today",
            "is the library open on sunday"],
 "fees":   ["how much is the exam fee", "last date for fees",
            "where can i pay the fee"],
 "lab":    ["book the ml lab", "is the lab free on friday",
            "reserve a lab for my class"]}
X = [t for k in train for t in train[k]]
y = [k for k in train for t in train[k]]
model = make_pipeline(CountVectorizer(),
                      MultinomialNB()).fit(X, y)
booked = {"friday"}                       # memory of the agent

def agent(text):
    t = text.lower()
    if re.search(r"\b(hi|hello)\b", t):   # rule based part
        return "rule", "Hello! How can I help you?"
    p = model.predict_proba([t])[0]     # machine learning part
    intent, conf = model.classes_[p.argmax()], p.max()
    c = f"{conf:.2f}"
    if conf < 0.5:                        # human in the loop
        return c, "I will ask a person to help you."
    if intent == "timing":
        return c, "The library is open 9 am-8 pm."
    if intent == "fees":
        return c, "Please see the fee page."
    day = re.search(r"\b\w+day\b", t)     # tool: lab calendar
    if not day: return c, "For which day?"
    day = day.group()
    if day in booked: return c, f"{day}: not free."
    booked.add(day)
    return c, f"The lab is booked for {day}."

for q in ["Hello", "Is the library open now?",
          "Book the lab for Friday", "Book the lab for Monday",
          "Book the lab for Monday", "Tell me a joke"]:
    print(q, "->", *agent(q))
