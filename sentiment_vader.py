"""
Sentiment Helper using VADER + Optional Custom CSV Lexicon
"""

import csv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class SentimentHelper:
    def __init__(self, lexicon_path=None, log_path: str = "sentiment_vader_output.txt"):
        """
        Initialize the sentiment analyzer.
        Optionally load custom lexicon from CSV.
        """
        self.analyzer = SentimentIntensityAnalyzer()
        self.log_path = log_path

        # Reset log file and write a header
        try:
            with open(self.log_path, 'w', encoding='utf-8') as fp:
                fp.write("SENTIMENT ANALYSIS USING SENTIMENT HELPER CLASS\n")
                fp.write("=" * 70 + "\n")
        except Exception:
            pass

        # Load custom lexicon if provided
        if lexicon_path:
            custom_lexicon = self._load_lexicon_from_csv(lexicon_path)
            self.analyzer.lexicon.update(custom_lexicon)

    def _load_lexicon_from_csv(self, path):
        """
        Reads CSV: word,score → returns dict
        """
        lexicon = {}
        with open(path, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                word = row["word"].strip().lower()
                score = float(row["score"])
                lexicon[word] = score
        return lexicon

    def label(self, compound_score):
        """
        Converts compound score to sentiment label
        """
        if compound_score >= 0.05:
            return 'positive'
        elif compound_score <= -0.05:
            return 'negative'
        else:
            return 'neutral'

    def analyze(self, text):
        """
        Analyze sentiment and return JSON-ready dictionary
        """
        scores = self.analyzer.polarity_scores(text)
        return {
            "text": text,
            "compound": scores["compound"],  # Final sentiment score
            "sentiment": self.label(scores["compound"]),
            "detail": {
                "neg": scores["neg"],
                "neu": scores["neu"],
                "pos": scores["pos"]
            }
        }

    def analyze_and_print(self, text):
        """
        Analyze sentiment and print results in log format (same as before)
        """
        result = self.analyze(text)
        lines = [
            f"",
            f"Text: {result['text']}",
            f"Negative Score: {result['detail']['neg']:.3f}",
            f"Neutral Score:  {result['detail']['neu']:.3f}",
            f"Positive Score: {result['detail']['pos']:.3f}",
            f"Compound Score: {result['compound']:.3f}",
            f"Sentiment: {result['sentiment'].upper()}",
            "-" * 70,
        ]

        # Print to console
        for line in lines:
            print(line)

        # Append to log file
        try:
            with open(self.log_path, 'a', encoding='utf-8') as fp:
                fp.write("\n".join(lines) + "\n")
        except Exception:
            pass


def main():
    # Example: using custom lexicon from CSV and log to txt
    helper = SentimentHelper("lexicon.csv")

    test_sentences = [
        "Makanannya mantap tapi pelayannya kampret sekali",
        "Saya sangat senang dengan pelayanan yang diberikan!",
        "Produknya biasa saja.",
        "This is terrible. I hate it."
    ]

    # Also log header to file via helper initialization already
    print("=" * 70)
    print("SENTIMENT ANALYSIS USING SENTIMENT HELPER CLASS")
    print("=" * 70)

    for sentence in test_sentences:
        helper.analyze_and_print(sentence)

if __name__ == "__main__":
    main()