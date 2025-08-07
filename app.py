# app.py - Main Flask Application

from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime
import uuid
import json
import openai
from anthropic import Antrhopic 
import sqlite3
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SESSION_TYPE'] = 'filesystem'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

Session(app)

class LSCIAnalyzer:
    """Core LSCI analysis functionality"""
    
    def __init__(self, df):
        self.df = df
        self.global_thresholds = self.calculate_global_thresholds()
    
    def calculate_global_thresholds(self):
        """Calculate shock thresholds from all countries"""
        all_z_scores = []
        window_size = 12
        
        for country in self.df['EconomyLabel'].unique():
            country_data = self.df[self.df['EconomyLabel'] == country].copy()
            country_data = country_data.dropna(subset=['Date', 'LSCI_Score']).sort_values('Date')
            
            if len(country_data) >= window_size * 2:
                country_data['rolling_mean'] = country_data['LSCI_Score'].rolling(window=window_size, center=True).mean()
                country_data['rolling_std'] = country_data['LSCI_Score'].rolling(window=window_size, center=True).std()
                country_data['z_score'] = (country_data['LSCI_Score'] - country_data['rolling_mean']) / country_data['rolling_std']
                
                valid_z_scores = country_data['z_score'].dropna()
                all_z_scores.extend(valid_z_scores.tolist())
        
        return {
            'moderate': 1.5,
            'severe': 2.0,
            'extreme': 2.5
        }
    
    def analyze_country_shocks(self, country, window_size=12):
        """Analyze shocks for specific country"""
        country_data = self.df[self.df['EconomyLabel'] == country].copy()
        country_data['Date'] = pd.to_datetime(country_data['MonthLabel'])
        country_data = country_data.dropna(subset=['Date', 'LSCI_Score']).sort_values('Date')
        
        if len(country_data) < window_size * 2:
            return None, "Insufficient data"
        
        # Calculate rolling statistics
        country_data['rolling_mean'] = country_data['LSCI_Score'].rolling(window=window_size, center=True).mean()
        country_data['rolling_std'] = country_data['LSCI_Score'].rolling(window=window_size, center=True).std()
        country_data['z_score'] = (country_data['LSCI_Score'] - country_data['rolling_mean']) / country_data['rolling_std']
        
        # Identify shocks
        shocks = []
        for _, row in country_data.dropna(subset=['z_score']).iterrows():
            abs_z = abs(row['z_score'])
            if abs_z > self.global_thresholds['moderate']:
                severity = 'Moderate'
                if abs_z > self.global_thresholds['severe']:
                    severity = 'Severe'
                if abs_z > self.global_thresholds['extreme']:
                    severity = 'Extreme'
                
                direction = 'positive' if row['z_score'] > 0 else 'negative'
                date_str = row['Date'].strftime('%Y-%m')
                
                shocks.append({
                    'date': date_str,
                    'severity': severity,
                    'direction': direction,
                    'z_score': round(row['z_score'], 2),
                    'lsci_score': round(row['LSCI_Score'], 2)
                })
        
        return country_data, shocks
    
    def generate_plot(self, country_data, country_name):
        """Generate matplotlib plot and return as base64"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Top plot: LSCI Score
        ax1.plot(country_data['Date'], country_data['LSCI_Score'], 'k-', linewidth=1.5, label='LSCI Score')
        ax1.plot(country_data['Date'], country_data['rolling_mean'], 'b-', linewidth=2, alpha=0.7, label='Rolling Mean')
        
        # Highlight shocks
        for severity, color in [('Moderate', 'orange'), ('Severe', 'red'), ('Extreme', 'darkred')]:
            mask = abs(country_data['z_score']) > self.global_thresholds[severity.lower()]
            if mask.any():
                ax1.scatter(country_data.loc[mask, 'Date'], 
                           country_data.loc[mask, 'LSCI_Score'],
                           c=color, s=60, alpha=0.8, label=f'{severity} Shock', zorder=5)
        
        ax1.set_title(f'Economic Shock Analysis: {country_name}', fontsize=14, fontweight='bold')
        ax1.set_ylabel('LSCI Score')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom plot: Z-Score
        ax2.plot(country_data['Date'], country_data['z_score'], 'k-', linewidth=1.5)
        ax2.axhline(y=1.5, color='orange', linestyle='--', alpha=0.7, label='Moderate')
        ax2.axhline(y=-1.5, color='orange', linestyle='--', alpha=0.7)
        ax2.axhline(y=2.0, color='red', linestyle='--', alpha=0.7, label='Severe')
        ax2.axhline(y=-2.0, color='red', linestyle='--', alpha=0.7)
        ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Z-Score')
        ax2.set_ylim(-4, 4)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Convert to base64
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=150, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return plot_url

class ConversationManager:
    """Manage chat conversations with persistent memory"""
    
    def __init__(self):
        self.init_db()
    
    def init_db(self):
        """Initialize SQLite database for conversation storage"""
        conn = sqlite3.connect('conversations.db')
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                timestamp DATETIME,
                role TEXT,
                message TEXT,
                context TEXT
            )
        ''')
        conn.commit()
        conn.close()
    
    def save_message(self, session_id, role, message, context=None):
        """Save message to database"""
        conn = sqlite3.connect('conversations.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO conversations (id, session_id, timestamp, role, message, context)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (str(uuid.uuid4()), session_id, datetime.now(), role, message, json.dumps(context) if context else None))
        conn.commit()
        conn.close()
    
    def get_conversation_history(self, session_id, limit=20):
        """Retrieve conversation history"""
        conn = sqlite3.connect('conversations.db')
        cursor = conn.cursor()
        cursor.execute('''
            SELECT role, message, context FROM conversations 
            WHERE session_id = ? 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', (session_id, limit))
        
        messages = []
        for row in cursor.fetchall():
            messages.append({
                'role': row[0],
                'message': row[1],
                'context': json.loads(row[2]) if row[2] else None
            })
        
        conn.close()
        return list(reversed(messages))  # Most recent last

class AIAnalyst:
    """AI-powered analysis of z-score data"""
    
    def __init__(self, api_provider="openai", api_key=None):
        self.provider = api_provider
        self.api_key = api_key
        
        if api_provider == "openai" and api_key:
            openai.api_key = api_key
        elif api_provider == "anthropic" and api_key:
            self.anthropic = Anthropic(api_key=api_key)
    
    def analyze_shocks(self, country, shocks, conversation_history=None):
        """Generate AI analysis of shock events"""
        
        # Format shocks for analysis
        shock_text = "\n".join([
            f"{shock['date']}: {shock['severity']} {shock['direction']} shock (z={shock['z_score']})"
            for shock in shocks
        ])
        
        # Build context from conversation history
        context = ""
        if conversation_history:
            recent_context = "\n".join([
                f"{msg['role']}: {msg['message']}" 
                for msg in conversation_history[-5:]  # Last 5 messages
            ])
            context = f"\nRecent conversation:\n{recent_context}\n"
        
        system_prompt = f"""You are a specialized maritime trade economist and LSCI (Liner Shipping Connectivity Index) expert. 
        
        Your expertise includes:
        - Global shipping route disruptions and their economic impacts
        - Maritime trade policy changes and port developments
        - Correlation between geopolitical events and shipping connectivity
        - Supply chain resilience and logistics efficiency analysis
        
        Analyze the following z-score shock events for {country} and provide detailed insights about potential maritime trade causes.
        Focus on specific dates, shipping routes, port operations, and economic factors.
        
        LSCI Shock Events for {country}:
        {shock_text}
        
        {context}
        
        Provide detailed analysis with:
        1. Specific maritime events that likely caused each shock
        2. Economic mechanisms explaining the impact
        3. Broader implications for {country}'s trade connectivity
        4. Follow-up questions for deeper analysis
        """
        
        try:
            if self.provider == "openai":
                response = openai.ChatCompletion.create(
                    model="gpt-4",  # Use GPT-4 for better analysis
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Please analyze these shock events for {country}."}
                    ],
                    max_tokens=1500,
                    temperature=0.7
                )
                return response.choices[0].message.content
            
            elif self.provider == "anthropic":
                message = self.anthropic.messages.create(
                    model="claude-3-sonnet-20240229",
                    max_tokens=1500,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": f"Please analyze these shock events for {country}."}
                    ]
                )
                return message.content[0].text
            
        except Exception as e:
            return f"AI Analysis Error: {str(e)}\n\nFallback analysis: The shock events show significant maritime trade disruptions that warrant further investigation."
    
    def chat_response(self, user_message, country_context, conversation_history):
        """Generate conversational response"""
        
        # Build conversation context
        history_text = "\n".join([
            f"{msg['role']}: {msg['message']}" 
            for msg in conversation_history[-10:]  # Last 10 messages
        ])
        
        system_prompt = f"""You are an expert LSCI maritime trade analyst chatbot. You specialize in interpreting economic shock data and connecting it to real-world maritime events.
        
        Current analysis context: {country_context}
        
        Conversation history:
        {history_text}
        
        Respond conversationally while maintaining your expertise in:
        - Maritime trade disruptions
        - Economic shock interpretation  
        - Historical shipping events
        - Supply chain analysis
        
        Be helpful, detailed, and ask follow-up questions to deepen the analysis.
        """
        
        try:
            if self.provider == "openai":
                response = openai.ChatCompletion.create(
                    model="gpt-4",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    max_tokens=800,
                    temperature=0.8
                )
                return response.choices[0].message.content
            
            elif self.provider == "anthropic":
                message = self.anthropic.messages.create(
                    model="claude-3-sonnet-20240229",
                    max_tokens=800,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_message}
                    ]
                )
                return message.content[0].text
                
        except Exception as e:
            return f"I'm having trouble connecting to the AI service. Error: {str(e)}"

# Initialize global objects
conv_manager = ConversationManager()

@app.route('/')
def index():
    """Main page"""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and initial analysis"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file and file.filename.endswith('.csv'):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
        
        # Load and analyze data
        try:
            df = pd.read_csv(filepath)
            session['analyzer'] = LSCIAnalyzer(df)
            session['countries'] = sorted(df['EconomyLabel'].unique())
            
            return jsonify({
                'success': True,
                'countries': session['countries'],
                'message': f'Successfully loaded {len(df)} records with {len(session["countries"])} countries'
            })
        except Exception as e:
            return jsonify({'error': f'Error processing file: {str(e)}'})
    
    return jsonify({'error': 'Invalid file type'})

@app.route('/analyze', methods=['POST'])
def analyze_country():
    """Analyze specific country and generate AI insights"""
    data = request.json
    country = data.get('country')
    api_provider = data.get('api_provider', 'openai')
    api_key = data.get('api_key')
    
    if 'analyzer' not in session:
        return jsonify({'error': 'No data loaded. Please upload a CSV file first.'})
    
    analyzer = session['analyzer']
    country_data, shocks = analyzer.analyze_country_shocks(country)
    
    if country_data is None:
        return jsonify({'error': shocks})  # shocks contains error message
    
    # Generate plot
    plot_url = analyzer.generate_plot(country_data, country)
    
    # Initialize AI analyst
    ai_analyst = AIAnalyst(api_provider, api_key)
    
    # Get conversation history
    conversation_history = conv_manager.get_conversation_history(session['session_id'])
    
    # Generate AI analysis
    ai_analysis = ai_analyst.analyze_shocks(country, shocks, conversation_history)
    
    # Save analysis to conversation
    conv_manager.save_message(
        session['session_id'], 
        'system', 
        f"Analysis completed for {country}", 
        {'country': country, 'shocks': shocks}
    )
    conv_manager.save_message(session['session_id'], 'assistant', ai_analysis)
    
    # Store current context in session
    session['current_country'] = country
    session['current_shocks'] = shocks
    session['ai_analyst'] = {'provider': api_provider, 'key': api_key}
    
    return jsonify({
        'success': True,
        'country': country,
        'shocks': shocks,
        'plot': plot_url,
        'ai_analysis': ai_analysis,
        'conversation_id': session['session_id']
    })

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    data = request.json
    user_message = data.get('message')
    
    if not user_message:
        return jsonify({'error': 'No message provided'})
    
    # Save user message
    conv_manager.save_message(session['session_id'], 'user', user_message)
    
    # Get AI response
    if 'ai_analyst' in session:
        ai_config = session['ai_analyst']
        ai_analyst = AIAnalyst(ai_config['provider'], ai_config['key'])
        
        # Get conversation history
        conversation_history = conv_manager.get_conversation_history(session['session_id'])
        
        # Build context
        country_context = ""
        if 'current_country' in session:
            country_context = f"Currently analyzing {session['current_country']} with {len(session.get('current_shocks', []))} shock events identified."
        
        # Generate response
        ai_response = ai_analyst.chat_response(user_message, country_context, conversation_history)
        
        # Save AI response
        conv_manager.save_message(session['session_id'], 'assistant', ai_response)
        
        return jsonify({
            'success': True,
            'response': ai_response,
            'session_id': session['session_id']
        })
    
    return jsonify({'error': 'AI analyst not initialized. Please run an analysis first.'})

@app.route('/conversation_history')
def get_conversation_history():
    """Get conversation history for display"""
    history = conv_manager.get_conversation_history(session['session_id'])
    return jsonify({'history': history})

if __name__ == '__main__':
    app.run(debug=True)