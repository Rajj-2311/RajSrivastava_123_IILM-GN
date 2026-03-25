from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
import io
import base64
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from models import db, Comment, SentimentAnalysis
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import plotly
import plotly.graph_objs as go
import json
import pandas as pd
from datetime import datetime

# Flask App Config
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///sentiment_analysis.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

# Initialize VADER analyzer
vader_analyzer = SentimentIntensityAnalyzer()

# ------------------ SENTIMENT FUNCTIONS ------------------

def analyze_sentiment_textblob(text):
    """Analyze sentiment using TextBlob"""
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    
    if polarity > 0.1:
        label = 'Positive'
    elif polarity < -0.1:
        label = 'Negative'
    else:
        label = 'Neutral'
    
    confidence = abs(polarity)
    return polarity, label, confidence


def analyze_sentiment_vader(text):
    """Analyze sentiment using VADER"""
    scores = vader_analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    confidence = abs(compound)
    return compound, label, confidence


# ------------------ WORD CLOUD ------------------

def generate_wordcloud(comments_list, sentiment_filter=None):
    if sentiment_filter:
        filtered_comments = [c['text'] for c in comments_list if c['sentiment'] == sentiment_filter]
    else:
        filtered_comments = [c['text'] for c in comments_list]

    text = ' '.join(filtered_comments)
    if not text.strip():
        return None

    custom_stopwords = set(STOPWORDS)
    custom_stopwords.update(['policy', 'government', 'people', 'think', 'good', 'bad'])

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        max_words=100,
        stopwords=custom_stopwords,
        colormap='viridis',
        collocations=False,
        relative_scaling=0.5,
        min_font_size=10
    ).generate(text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')

    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', bbox_inches='tight', dpi=150)
    img_buffer.seek(0)
    plt.close()

    img_base64 = base64.b64encode(img_buffer.read()).decode()
    return f"data:image/png;base64,{img_base64}"


# ------------------ ROUTES ------------------

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    comments_text = request.form.get('comments')
    method = request.form.get('method', 'textblob')
    session_name = request.form.get('session_name', f"Analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    if not comments_text:
        flash("Please enter comments to analyze", "error")
        return redirect(url_for('index'))

    comment_lines = [line.strip() for line in comments_text.split('\n') if line.strip()]
    if not comment_lines:
        flash("No valid comments found", "error")
        return redirect(url_for('index'))

    results = []
    sentiment_counts = {'Positive': 0, 'Negative': 0, 'Neutral': 0}
    total_sentiment = 0

    for comment_text in comment_lines:
        if method == 'vader':
            score, label, confidence = analyze_sentiment_vader(comment_text)
        else:
            score, label, confidence = analyze_sentiment_textblob(comment_text)

        comment = Comment(
            text=comment_text,
            sentiment_score=score,
            sentiment_label=label,
            confidence=confidence,
            method=method.upper()
        )
        db.session.add(comment)

        results.append({
            'text': comment_text,
            'sentiment': label,
            'score': round(score, 3),
            'confidence': round(confidence, 3)
        })

        sentiment_counts[label] += 1
        total_sentiment += score

    total_comments = len(comment_lines)
    avg_sentiment = total_sentiment / total_comments if total_comments else 0

    analysis = SentimentAnalysis(
        session_name=session_name,
        total_comments=total_comments,
        positive_count=sentiment_counts['Positive'],
        negative_count=sentiment_counts['Negative'],
        neutral_count=sentiment_counts['Neutral'],
        avg_sentiment=avg_sentiment
    )
    db.session.add(analysis)
    db.session.commit()

    chart_data = create_sentiment_chart(sentiment_counts)

    try:
        overall_wordcloud = generate_wordcloud(results)
        positive_wordcloud = generate_wordcloud(results, 'Positive') if sentiment_counts['Positive'] else None
        negative_wordcloud = generate_wordcloud(results, 'Negative') if sentiment_counts['Negative'] else None
        neutral_wordcloud = generate_wordcloud(results, 'Neutral') if sentiment_counts['Neutral'] else None
    except Exception as e:
        print(f"Word cloud error: {e}")
        overall_wordcloud = positive_wordcloud = negative_wordcloud = neutral_wordcloud = None

    return render_template('results.html',
        results=results,
        sentiment_counts=sentiment_counts,
        avg_sentiment=round(avg_sentiment, 3),
        total_comments=total_comments,
        session_name=session_name,
        chart_data=chart_data,
        method=method.upper(),
        overall_wordcloud=overall_wordcloud,
        positive_wordcloud=positive_wordcloud,
        negative_wordcloud=negative_wordcloud,
        neutral_wordcloud=neutral_wordcloud
    )


# ------------------ CHART CREATION ------------------

def create_sentiment_chart(sentiment_counts):
    labels = list(sentiment_counts.keys())
    values = list(sentiment_counts.values())

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        marker=dict(colors=['#28a745', '#dc3545', '#ffc107']),
        hole=0.3
    )])

    fig.update_layout(title="Sentiment Distribution")
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


# ------------------ OTHER ROUTES ------------------

@app.route('/history')
def history():
    analyses = SentimentAnalysis.query.order_by(SentimentAnalysis.analysis_date.desc()).all()
    return render_template('history.html', analyses=analyses)


@app.route('/api/comments')
def api_comments():
    comments = Comment.query.order_by(Comment.timestamp.desc()).limit(100).all()
    return jsonify([{
        'id': c.id,
        'text': c.text,
        'sentiment': c.sentiment_label,
        'score': c.sentiment_score,
        'confidence': c.confidence,
        'method': c.method,
        'timestamp': c.timestamp.isoformat()
    } for c in comments])


@app.route('/export/<int:analysis_id>')
def export_analysis(analysis_id):
    analysis = SentimentAnalysis.query.get_or_404(analysis_id)
    comments = Comment.query.filter(
        Comment.timestamp >= analysis.analysis_date
    ).order_by(Comment.timestamp.desc()).all()

    data = [{
        'Comment': c.text,
        'Sentiment': c.sentiment_label,
        'Score': c.sentiment_score,
        'Confidence': c.confidence,
        'Method': c.method,
        'Timestamp': c.timestamp
    } for c in comments]

    df = pd.DataFrame(data)
    from flask import make_response
    output = df.to_csv(index=False)
    response = make_response(output)
    response.headers["Content-Disposition"] = f"attachment; filename=sentiment_analysis_{analysis_id}.csv"
    response.headers["Content-type"] = "text/csv"
    return response


# ------------------ MAIN ------------------

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
