import re
import math
from collections import defaultdict

STOP_WORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "at", "by", "with", "from",
    "and", "or", "but", "is", "are", "was", "were", "be", "been", "has", "have",
    "had", "do", "does", "did", "this", "that", "it", "i", "you", "your", "he",
    "she", "they", "we", "us", "me", "my"
}

SPAM_KEYWORDS = [
    "free money", "click here", "click now", "guaranteed", "no risk", "winner", "congratulations",
    "act now", "limited time", "buy now", "earn money", "work from home",
    "100% free", "cash bonus", "credit card", "loan approved", "make money fast",
    "weight loss", "enlargement", "viagra", "casino", "lottery", "prize",
    "unsubscribe", "opt out", "dear friend", "dear beneficiary", "won"
]

SUSPICIOUS_PATTERNS = [
    r'\b(FREE|WINNER|URGENT|ALERT)\b',
    r'[A-Z]{5,}',
    r'https?://\d+\.\d+\.\d+\.\d+',
    r'(.)\1{4,}',
    r'\$[\d,]+',
    r'\b\d{1,3}%\s*(off|discount|free)\b',
    r'!{2,}',  # 2 or more exclamation marks
]

TRAINING_DATA = [
    {"text": "You won a prize! Click here to claim your FREE money now. Limited time offer!", "label": "spam"},
    {"text": "Congratulations! You have been selected. Act now to claim $10,000.", "label": "spam"},
    {"text": "Earn money fast with no risk. 100% free to join. Buy now!", "label": "spam"},
    {"text": "URGENT: Loan approved. No credit check. Guaranteed cash bonus today!", "label": "spam"},
    {"text": "Dear Friend, click here to claim your FREE cash. http://192.168.1.1/claim", "label": "spam"},
    {"text": "Exclusive weight loss offer. Lose 30 pounds in 30 days. 50% off!", "label": "spam"},
    {"text": "Team meeting tomorrow at 10am. Please confirm attendance.", "label": "ham"},
    {"text": "The deployment is complete. All services are running normally.", "label": "ham"},
    {"text": "Please find the invoice for last month attached.", "label": "ham"},
    {"text": "Q3 report is ready for review before Friday's meeting.", "label": "ham"},
    {"text": "Your package has been shipped. Expected delivery is Thursday.", "label": "ham"},
    {"text": "Can you send me the updated project timeline?", "label": "ham"},
]


class SpamFilter:
    def __init__(self, threshold=4.0):
        self.threshold = threshold
        self.spam_docs_count = sum(1 for d in TRAINING_DATA if d["label"] == "spam")
        self.ham_docs_count = sum(1 for d in TRAINING_DATA if d["label"] == "ham")
        
        # Word counts tracking document frequency (number of documents containing the word)
        self.spam_word_docs = defaultdict(int)
        self.ham_word_docs = defaultdict(int)
        self.all_words = set()
        self._train(TRAINING_DATA)

    def _get_clean_words(self, text):
        words = re.findall(r'\b\w+\b', text.lower())
        return [w for w in words if w not in STOP_WORDS]

    def _train(self, data):
        for entry in data:
            words = set(self._get_clean_words(entry["text"]))
            self.all_words.update(words)
            target = self.spam_word_docs if entry["label"] == "spam" else self.ham_word_docs
            for w in words:
                target[w] += 1

    def _bayes_score(self, text):
        words = set(self._get_clean_words(text))
        score = 0.0
        for word in words:
            if word not in self.all_words:
                continue
            # Bernoulli Naive Bayes: P(word | Class)
            # Laplace smoothing adds 1 to numerator and 2 to denominator
            p_spam = (self.spam_word_docs[word] + 1) / (self.spam_docs_count + 2)
            p_ham = (self.ham_word_docs[word] + 1) / (self.ham_docs_count + 2)
            score += math.log(p_spam / p_ham)
        return score

    def _rule_score(self, text):
        score = 0.0
        lower = text.lower()
        for keyword in SPAM_KEYWORDS:
            if keyword in lower:
                score += 1.0
        for pattern in SUSPICIOUS_PATTERNS:
            # Match character-case specifically if checking for consecutive capitals,
            # but case-insensitively for others to be robust.
            if '[A-Z]' in pattern:
                flags = 0
            else:
                flags = re.IGNORECASE
            score += len(re.findall(pattern, text, flags)) * 1.5
        return score

    def classify(self, text):
        rule = self._rule_score(text)
        bayes = self._bayes_score(text)
        total = rule + bayes
        verdict = "SPAM" if total >= self.threshold else "HAM"
        
        # Standard Sigmoid confidence mapping protected against exponential overflow:
        diff = total - self.threshold
        if diff < -700:
            p_spam = 0.0
        elif diff > 700:
            p_spam = 1.0
        else:
            p_spam = 1 / (1 + math.exp(-1.0 * diff))
        
        if verdict == "SPAM":
            confidence = round(p_spam * 100)
        else:
            confidence = round((1 - p_spam) * 100)
            
        return {
            "verdict": verdict,
            "confidence": confidence,
            "total_score": round(total, 3),
            "rule_score": round(rule, 3),
            "bayes_score": round(bayes, 3),
        }



def main():
    sf = SpamFilter(threshold=4.0)
    print("Spam Detector — type text and press Enter. Type 'quit' to exit.\n")

    while True:
        text = input("Enter text: ").strip()
        if text.lower() in ("quit", "exit"):
            break
        if not text:
            print("No input provided.\n")
            continue

        result = sf.classify(text)
        print(f"\nVerdict    : {result['verdict']}")
        print(f"Confidence : {result['confidence']}%")
        print(f"Score      : {result['total_score']} (rules: {result['rule_score']}, bayes: {result['bayes_score']})")
        print("-" * 50 + "\n")


if __name__ == "__main__":
    main()
