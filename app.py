import os
import sqlite3
import base64
import tempfile
from datetime import datetime
from io import BytesIO

import pandas as pd
import numpy as np
import torch
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from flask import (
    Flask, render_template, request, redirect, 
    url_for, send_from_directory, flash, abort
)
from flask_bcrypt import Bcrypt
from flask_login import (
    LoginManager, UserMixin, 
    login_user, login_required, 
    logout_user, current_user
)
from werkzeug.utils import secure_filename
from fpdf import FPDF
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, 
    recall_score, f1_score, roc_auc_score, 
    confusion_matrix
)
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.callbacks import Callback
from catboost import CatBoostClassifier

# Initialize Flask application
app = Flask(__name__)
app.config.update({
    'IMAGE_FOLDER' : 'static/images',
    'UPLOAD_FOLDER': 'static/uploads',
    'RESULTS_FOLDER': 'static/results',
    'MAX_CONTENT_LENGTH': 16 * 1024 * 1024,  # 16MB limit
    'SECRET_KEY': '7a9b2c4d6e8f1a3b5c7d9e0f2a4b6c8d',
    'DATABASE': 'database/users.db',
    'SESSION_COOKIE_SECURE': True,
    'SESSION_COOKIE_HTTPONLY': True,
    'SESSION_COOKIE_SAMESITE': 'Lax',
    'PERMANENT_SESSION_LIFETIME': 3600  # 1 hour session
})

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
os.makedirs('database', exist_ok=True)

# Initialize extensions
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Database setup
def get_db_connection():
    conn = sqlite3.connect(app.config['DATABASE'])
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with app.app_context():
        conn = get_db_connection()
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP
            )
        ''')
        conn.commit()
        conn.close()

init_db()

# User model
class User(UserMixin):
    def __init__(self, user_id, username, email):
        self.id = user_id
        self.username = username
        self.email = email

@login_manager.user_loader
def load_user(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()
    if user:
        return User(user['id'], user['username'], user['email'])
    return None

# Helper functions
def plot_to_base64():
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'csv'}

# Data processing functions
def process_network_sessions(input_csv):
    try:
        df = pd.read_csv(input_csv)
        df['Time'] = pd.to_numeric(df['Time'], errors='coerce')
        df = df.dropna(subset=['Time'])
        
        required_columns = ['Source', 'Destination', 'Protocol', 'Destination Port', 'Length', 'Info']
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

        STANDARD_PORTS = {
            'HTTP': 80, 'HTTPS': 443, 'TLS': 443, 'QUIC': 443,
            'SSH': 22, 'DNS': 53, 'FTP': 21, 'SMTP': 25, 'TELNET': 23
        }

        KNOWN_MALICIOUS_PORTS = {
            4444, 31337, 666, 2323, 2525, 5555, 1243, 6711, 6776, 1337,
            6667, 12345, 12346, 2745, 6129, 47808, 8080, 8443, 10000, 903
        }

        def get_encryption(protocol):
            protocol = str(protocol).upper()
            if 'TLS' in protocol or protocol == 'QUIC':
                return 'AES'
            elif protocol == 'SSH':
                return 'DES'
            return 'None'

        source_features = df.groupby('Source').agg(
            source_total_packets=('Length', 'count'),
            source_packet_rate=('Time', lambda x: len(x)/(x.max() - x.min() + 1e-6)),
            source_packet_size_std=('Length', 'std'),
            source_unique_dest_ports=('Destination Port', 'nunique')
        ).reset_index()

        sessions = []
        for (source, dest, protocol, dest_port), group in df.groupby(
            ['Source', 'Destination', 'Protocol', 'Destination Port']):
            
            protocol_clean = protocol.split('v')[0].split('V')[0].strip().upper()
            is_nonstandard = 0
            if protocol_clean in STANDARD_PORTS and dest_port != STANDARD_PORTS[protocol_clean]:
                is_nonstandard = 1

            syn_count = group['Info'].str.contains('SYN', case=False).sum()
            ack_count = group['Info'].str.contains('ACK', case=False).sum()
            syn_flood = 1 if syn_count > 3 and (syn_count > 2 * ack_count) else 0
            is_malicious_port = 1 if dest_port in KNOWN_MALICIOUS_PORTS else 0

            sessions.append({
                'Source': source,
                'network_packet_size': group['Length'].sum(),
                'protocol_type': protocol_clean,
                'session_duration': group['Time'].max() - group['Time'].min(),
                'encryption_used': get_encryption(protocol_clean),
                'is_nonstandard_port': is_nonstandard,
                'syn_flood_indicator': syn_flood,
                'is_malicious_port': is_malicious_port,
                'dest_port': dest_port,
                'packet_count': len(group)
            })

        sessions_df = pd.DataFrame(sessions).merge(source_features, on='Source', how='left')
        sessions_df['source_packet_size_std'] = sessions_df['source_packet_size_std'].fillna(0)
        sessions_df['source_packet_rate'] = sessions_df['source_packet_rate'].fillna(0)
        
        return sessions_df
    
    except Exception as e:
        app.logger.error(f"Error processing data: {str(e)}")
        return None

def preprocess_data(processed_df):
    try:
        data = processed_df.copy()
        data['label'] = (
            (data['source_packet_rate'] > 200) |
            (data['is_nonstandard_port'] == 1) |
            (data['syn_flood_indicator'] == 1) |
            (data['is_malicious_port'] == 1) |
            (data['source_packet_size_std'] > 200) |
            (data['encryption_used'] == 'None') & 
             (data['protocol_type'].isin({'HTTP', 'FTP', 'TELNET'}))
        ).astype(int)

        data['packet_size_ratio'] = data['network_packet_size'] / (data['session_duration'] + 1e-6)
        data['ports_per_packet'] = data['source_unique_dest_ports'] / (data['packet_count'] + 1e-6)
        data['port_entropy'] = data.groupby('Source')['dest_port'].transform(
            lambda x: -sum(x.value_counts(normalize=True) * np.log2(x.value_counts(normalize=True) + 1e-6)))

        categorical_cols = ["protocol_type", "encryption_used"]
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoded_data = encoder.fit_transform(data[categorical_cols])
        encoded_df = pd.DataFrame(encoded_data, columns=encoder.get_feature_names_out(categorical_cols))

        numerical_cols = [
            'network_packet_size', 'session_duration', 'source_packet_rate',
            'source_packet_size_std', 'packet_count', 'packet_size_ratio',
            'ports_per_packet', 'port_entropy', 'is_nonstandard_port',
            'syn_flood_indicator', 'is_malicious_port'
        ]
        scaler = StandardScaler()
        scaled_df = pd.DataFrame(scaler.fit_transform(data[numerical_cols]), columns=numerical_cols)

        return pd.concat([scaled_df, encoded_df, data['label']], axis=1)
    
    except Exception as e:
        app.logger.error(f"Error in preprocessing: {str(e)}")
        return None

class TabNetTrainer:
    def __init__(self):
        self.model = None
        self.feature_importances = None
        
    def prepare_data(self, preprocessed_df):
        """
        Prepare data for TabNet training with proper validation split
        """
        X = preprocessed_df.drop("label", axis=1)
        y = preprocessed_df["label"].values
        
        # Initial train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=0.2, 
            stratify=y,
            random_state=42
        )
        
        # Further split training data for validation
        X_train, X_valid, y_train, y_valid = train_test_split(
            X_train, y_train,
            test_size=0.25,  # 0.25 * 0.8 = 0.2 of total data
            stratify=y_train,
            random_state=42
        )
        
        # Apply SMOTE only to training data
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        
        return {
            'X_train': X_train_res,
            'y_train': y_train_res,
            'X_valid': X_valid,
            'y_valid': y_valid,
            'X_test': X_test,
            'y_test': y_test,
            'feature_names': X.columns.tolist()
        }

    def initialize_model(self):
        """
        Initialize TabNet model with optimized parameters
        """
        tabnet_params = {
            'n_d': 64,
            'n_a': 64,
            'n_steps': 5,
            'gamma': 1.3,
            'cat_idxs': [],
            'cat_dims': [],
            'cat_emb_dim': 1,
            'n_independent': 2,
            'n_shared': 2,
            'epsilon': 1e-15,
            'momentum': 0.02,
            'lambda_sparse': 1e-3,
            'optimizer_fn': torch.optim.AdamW,
            'optimizer_params': dict(lr=2e-2, weight_decay=1e-5),
            'scheduler_params': {
                "step_size": 20,
                "gamma": 0.8
            },
            'scheduler_fn': torch.optim.lr_scheduler.StepLR,
            'mask_type': 'sparsemax',
            'device_name': 'auto',
            'seed': 42
        }
        
        self.model = TabNetClassifier(**tabnet_params)
        return self.model

    def train_model(self, X_train, y_train, X_valid, y_valid):
        """
        Train TabNet model with early stopping and proper callbacks
        """
        class MetricsLogger(Callback):
            def __init__(self):
                self.metrics = []
                self.best_auc = 0
                
            def on_epoch_end(self, epoch, logs=None):
                current_auc = logs.get('val_auc')
                if current_auc > self.best_auc:
                    self.best_auc = current_auc
                self.metrics.append(logs)
                
        metrics_logger = MetricsLogger()
        
        train_params = {
            'max_epochs': 100,
            'patience': 15,
            'batch_size': 1024,
            'virtual_batch_size': 128,
            'num_workers': 0,
            'drop_last': False,
            'eval_metric': ['auc', 'accuracy'],
            'callbacks': [metrics_logger]
        }
        
        self.model.fit(
            X_train=X_train.values.astype(np.float32),
            y_train=y_train,
            eval_set=[(X_valid.values.astype(np.float32), y_valid)],
            eval_name=['valid'],
            eval_metric=['auc', 'accuracy'],
            **train_params
        )
        
        return metrics_logger

    def evaluate_model(self, X_test, y_test):
        """
        Evaluate model performance on test set
        """
        y_pred = self.model.predict(X_test.values.astype(np.float32))
        y_proba = self.model.predict_proba(X_test.values.astype(np.float32))[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba)
        }
        
        cm = confusion_matrix(y_test, y_pred)
        
        return metrics, cm

    def analyze_feature_importance(self, feature_names):
        """
        Analyze and visualize feature importance
        """
        self.feature_importances = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': self.feature_importances
        }).sort_values('Importance', ascending=False)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(x='Importance', y='Feature', data=importance_df.head(20))
        plt.title('Top 20 Feature Importances from TabNet')
        plt.tight_layout()
        
        # Convert plot to base64 for web display
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=120)
        plt.close()
        plot_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        
        return plot_base64, importance_df

    def save_model(self, filepath):
        """
        Save trained model to file
        """
        self.model.save_model(filepath)

    def load_model(self, filepath):
        """
        Load model from file
        """
        self.model = TabNetClassifier()
        self.model.load_model(filepath)
        return self.model

def run_tabnet_analysis(preprocessed_df):
    """
    Complete workflow for TabNet analysis
    """
    trainer = TabNetTrainer()
    
    # Prepare data
    data = trainer.prepare_data(preprocessed_df)
    
    # Initialize and train model
    trainer.initialize_model()
    metrics_logger = trainer.train_model(
        data['X_train'],
        data['y_train'],
        data['X_valid'],
        data['y_valid']
    )
    
    # Evaluate on test set
    metrics, cm = trainer.evaluate_model(data['X_test'], data['y_test'])
    
    # Get feature importance
    importance_plot, importance_df = trainer.analyze_feature_importance(data['feature_names'])
    
    # Generate confusion matrix plot
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('TabNet Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # Convert confusion matrix to base64
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    plt.close()
    cm_plot = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    return {
        'metrics': metrics,
        'confusion_matrix': cm_plot,
        'feature_importance': {
            'plot': importance_plot,
            'data': importance_df.to_dict('records')
        },
        'best_auc': max([log.get('val_auc', 0) for log in metrics_logger.metrics])
    }

def modeling_main(preprocessed_df):
    try:
        X = preprocessed_df.drop("label", axis=1)
        y = preprocessed_df["label"].values
        feature_names = X.columns.tolist()

        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X, y)
        X_res = pd.DataFrame(X_res, columns=feature_names)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_res, y_res, test_size=0.2, stratify=y_res, random_state=42
        )

        models = {
            "TabNet": TabNetClassifier(
                optimizer_fn=torch.optim.Adam,
                optimizer_params=dict(lr=2e-2),
                scheduler_params={"step_size": 10, "gamma": 0.9},
                verbose=0,
                seed=42
            ),
            "CatBoost": CatBoostClassifier(
                iterations=500,
                learning_rate=0.05,
                depth=6,
                verbose=0,
                auto_class_weights='Balanced'
            ),
            "LightGBM": lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                force_col_wise=True,
                class_weight='balanced'
            ),
            "Stacking": StackingClassifier(
                estimators=[
                    ('cb', CatBoostClassifier(verbose=0)),
                    ('lgbm', lgb.LGBMClassifier(force_col_wise=True))
                ],
                final_estimator=LogisticRegression(class_weight='balanced'),
                cv=5
            )
        }

        results = []
        confusion_matrices = {}
        for name, model in models.items():
            app.logger.info(f"Training {name} model...")
            
            if name == "TabNet":
                X_train_np = X_train.values.astype(np.float32)
                X_test_np = X_test.values.astype(np.float32)
                
                model.fit(
                    X_train_np, y_train,
                    eval_set=[(X_test_np, y_test)],
                    max_epochs=50,
                    patience=10,
                    batch_size=64
                )
                
                y_pred = model.predict(X_test_np)
                y_proba = model.predict_proba(X_test_np)[:, 1]
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else [0]*len(y_test)

            metrics = {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
                "ROC-AUC": round(roc_auc_score(y_test, y_proba), 4) if len(np.unique(y_test)) > 1 else 0
            }
            results.append(metrics)

            cm = confusion_matrix(y_test, y_pred)
            confusion_matrices[name] = cm

        results_df = pd.DataFrame(results)
        return results_df, confusion_matrices, X_res, y_res, preprocessed_df
    
    except Exception as e:
        app.logger.error(f"Error in modeling: {str(e)}")
        return None, None, None, None, None

def generate_malicious_traffic_pie(processed_df):
    try:
        if processed_df is None:
            return None
            
        malicious_count = len(processed_df[processed_df['is_malicious_port'] == 1])
        benign_count = len(processed_df) - malicious_count
        
        plt.figure(figsize=(8, 8))
        
        if malicious_count == 0:
            plt.text(0.5, 0.5, 'No Malicious Traffic Detected', 
                    horizontalalignment='center', verticalalignment='center',
                    fontsize=14, fontweight='bold')
            plt.title('Malicious Traffic Detection', fontsize=16)
        else:
            labels = ['Malicious Traffic', 'Benign Traffic']
            sizes = [malicious_count, benign_count]
            colors = ['#ff0000', '#66b3ff']
            explode = (0.1, 0)
            
            plt.pie(sizes, explode=explode, labels=labels, colors=colors,
                   autopct='%1.1f%%', shadow=True, startangle=90)
            plt.title('Percentage of Malicious Traffic Detected', fontsize=16)
            plt.legend(loc='lower left', bbox_to_anchor=(-0.4, 0.1),
                      handletextpad=0.5, borderpad=0.5)
        
        plt.axis('equal')
        plt.tight_layout()
        
        return plot_to_base64()
        
    except Exception as e:
        app.logger.error(f"Error creating pie chart: {str(e)}")
        return None

def generate_general_statistics(processed_df):
    stats = {}
    try:
        stats['total_sessions'] = len(processed_df)
        stats['avg_duration'] = round(processed_df['session_duration'].mean(), 2)
        stats['avg_packet_size'] = round(processed_df['network_packet_size'].mean(), 2)
        stats['unique_ips'] = processed_df['Source'].nunique()
        
        selected_protocols = ['QUIC', 'TCP', 'DNS', 'FTP', 'SMTP']
        protocol_data = processed_df[processed_df['protocol_type'].isin(selected_protocols)]
        
        plt.figure(figsize=(8, 8))
        protocol_dist = protocol_data['protocol_type'].value_counts()
        
        other_count = len(processed_df) - protocol_dist.sum()
        if other_count > 0:
            protocol_dist['Other'] = other_count
        
        protocol_dist.plot(kind='pie', autopct='%1.1f%%', startangle=90, 
                          pctdistance=0.85, labeldistance=1.05)
        plt.title('Protocol Distribution (Selected Protocols)')
        plt.ylabel('')
        stats['protocol_chart'] = plot_to_base64()
        
        plt.figure(figsize=(10, 6))
        top_ips = processed_df['Source'].value_counts().head(10)
        top_ips.plot(kind='bar')
        plt.title('Top 10 Most Active IP Addresses')
        plt.xlabel('IP Address')
        plt.ylabel('Session Count')
        plt.tight_layout()
        stats['top_ips_chart'] = plot_to_base64()
        
        plt.figure(figsize=(10, 6))
        sns.histplot(processed_df['session_duration'], bins=50, kde=True)
        plt.title('Session Duration Distribution')
        plt.xlabel('Duration (seconds)')
        plt.ylabel('Count')
        plt.tight_layout()
        stats['duration_dist_chart'] = plot_to_base64()
        
        return stats
    
    except Exception as e:
        app.logger.error(f"Error generating statistics: {str(e)}")
        return None

def generate_confusion_matrices(confusion_matrices):
    cm_images = {}
    for name, cm in confusion_matrices.items():
        plt.figure(figsize=(6, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        cm_images[name] = plot_to_base64()
        plt.close()
    return cm_images

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, 'Network Traffic Analysis Report', 0, 1, 'C')
        self.ln(10)
    
    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf_report(processed_df, results_df, malicious_summary, confusion_matrices, filename):
    try:
        pdf = PDF()
        pdf.add_page()
        pdf.set_font("Arial", size=10)
        
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, "Network Traffic Analysis Report", 0, 1, 'C')
        pdf.ln(10)
        
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "Summary Statistics", 0, 1)
        pdf.set_font("Arial", size=10)
        
        stats = [
            ["Total Sessions", len(processed_df)],
            ["Malicious Sessions", malicious_summary['total_malicious']],
            ["Average Duration", f"{round(processed_df['session_duration'].mean(), 2)} sec"],
            ["Unique IPs", processed_df['Source'].nunique()]
        ]
        
        for stat in stats:
            pdf.cell(50, 8, stat[0] + ":", 0, 0)
            pdf.cell(0, 8, str(stat[1]), 0, 1)
        
        pdf.ln(5)
        
        if malicious_summary['total_malicious'] > 0:
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 10, "Top Malicious Ports", 0, 1)
            pdf.set_font("Arial", size=10)
            for port, count in malicious_summary['top_ports'].items():
                pdf.cell(0, 8, f"Port {port}: {count} sessions", 0, 1)
            
            pdf.ln(5)
            
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 10, "Top Malicious IPs", 0, 1)
            pdf.set_font("Arial", size=10)
            for ip, count in malicious_summary['top_ips'].items():
                pdf.cell(0, 8, f"{ip}: {count} sessions", 0, 1)
        
        pdf.ln(10)
        
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "Model Performance Evaluation", 0, 1)
        pdf.set_font("Arial", size=10)
        
        pdf.set_fill_color(200, 220, 255)
        col_widths = [40, 25, 25, 25, 25, 25]
        headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        
        for i, header in enumerate(headers):
            pdf.cell(col_widths[i], 10, header, 1, 0, 'C', 1)
        pdf.ln()
        
        pdf.set_fill_color(255, 255, 255)
        for _, row in results_df.iterrows():
            pdf.cell(col_widths[0], 10, row['Model'], 1)
            pdf.cell(col_widths[1], 10, f"{row['Accuracy']:.4f}", 1, 0, 'C')
            pdf.cell(col_widths[2], 10, f"{row['Precision']:.4f}", 1, 0, 'C')
            pdf.cell(col_widths[3], 10, f"{row['Recall']:.4f}", 1, 0, 'C')
            pdf.cell(col_widths[4], 10, f"{row['F1-Score']:.4f}", 1, 0, 'C')
            pdf.cell(col_widths[5], 10, f"{row['ROC-AUC']:.4f}", 1, 0, 'C')
            pdf.ln()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            plt.figure(figsize=(10, 6))
            top_ips = processed_df['Source'].value_counts().head(10)
            top_ips.plot(kind='bar')
            plt.title('Top 10 Most Active IP Addresses')
            plt.xlabel('IP Address')
            plt.ylabel('Session Count')
            plt.tight_layout()
            
            top_ips_path = os.path.join(temp_dir, "top_ips.png")
            plt.savefig(top_ips_path, bbox_inches='tight', dpi=120)
            plt.close()
            
            pdf.add_page()
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 10, "Top 10 Most Active IP Addresses", 0, 1)
            pdf.image(top_ips_path, x=30, w=150)
            
            if malicious_summary['total_malicious'] > 0:
                pie_chart = generate_malicious_traffic_pie(processed_df)
                pie_path = os.path.join(temp_dir, "pie.png")
                with open(pie_path, "wb") as f:
                    f.write(base64.b64decode(pie_chart))
                
                pdf.add_page()
                pdf.set_font("Arial", 'B', 12)
                pdf.cell(0, 10, "Malicious Traffic Distribution", 0, 1)
                pdf.image(pie_path, x=50, w=110)
            
            if confusion_matrices:
                cm_images = generate_confusion_matrices(confusion_matrices)
                for name, cm_image in cm_images.items():
                    pdf.add_page()
                    pdf.set_font("Arial", 'B', 12)
                    pdf.cell(0, 10, f"{name} Confusion Matrix", 0, 1)
                    
                    cm_path = os.path.join(temp_dir, f"cm_{name}.png")
                    with open(cm_path, "wb") as f:
                        f.write(base64.b64decode(cm_image))
                    
                    pdf.image(cm_path, x=50, w=110)
        
        pdf_path = os.path.join(app.config['RESULTS_FOLDER'], filename)
        pdf.output(pdf_path)
        
        return pdf_path
        
    except Exception as e:
        app.logger.error(f"Error generating PDF report: {str(e)}")
        return None

def generate_excel_report(processed_df, results_df, malicious_summary, filename):
    try:
        output = BytesIO()
        
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            processed_df.to_excel(writer, sheet_name='Network Sessions', index=False)
            results_df.to_excel(writer, sheet_name='Model Results', index=False)
            
            malicious_data = {
                'Metric': ['Total Malicious Sessions', 'Top Malicious Ports', 'Top Malicious IPs'],
                'Value': [
                    malicious_summary['total_malicious'],
                    str(malicious_summary['top_ports']),
                    str(malicious_summary['top_ips'])
                ]
            }
            pd.DataFrame(malicious_data).to_excel(writer, sheet_name='Threat Summary', index=False)
            
            stats_data = {
                'Statistic': ['Total Sessions', 'Average Duration', 'Unique IPs'],
                'Value': [
                    len(processed_df),
                    round(processed_df['session_duration'].mean(), 2),
                    processed_df['Source'].nunique()
                ]
            }
            pd.DataFrame(stats_data).to_excel(writer, sheet_name='Statistics', index=False)
        
        output.seek(0)
        
        report_path = os.path.join(app.config['RESULTS_FOLDER'], filename)
        with open(report_path, 'wb') as f:
            f.write(output.getbuffer())
            
        return report_path
        
    except Exception as e:
        app.logger.error(f"Error generating Excel report: {str(e)}")
        return None

def generate_reports(processed_df, results_df, malicious_summary, confusion_matrices, base_filename):
    try:
        excel_filename = f"{base_filename}.xlsx"
        excel_path = generate_excel_report(processed_df, results_df, malicious_summary, excel_filename)
        
        pdf_filename = f"{base_filename}.pdf"
        pdf_path = generate_pdf_report(processed_df, results_df, malicious_summary, confusion_matrices, pdf_filename)
        
        if not excel_path or not pdf_path:
            return None
        
        return {
            'excel_filename': excel_filename,
            'pdf_filename': pdf_filename
        }
        
    except Exception as e:
        app.logger.error(f"Error generating reports: {str(e)}")
        return None
    
@app.route('/static/<path:filename>')
def static_files(filename):
    """Serve static files directly (optional but useful for debugging)"""
    return send_from_directory

# Application routes
@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if len(username) < 4:
            flash('Username must be at least 4 characters long', 'danger')
            return redirect(url_for('register'))
        if len(password) < 8:
            flash('Password must be at least 8 characters long', 'danger')
            return redirect(url_for('register'))
        if password != confirm_password:
            flash('Passwords do not match', 'danger')
            return redirect(url_for('register'))
        if not email or '@' not in email:
            flash('Please enter a valid email address', 'danger')
            return redirect(url_for('register'))

        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

        conn = get_db_connection()
        try:
            cursor = conn.execute(
                'INSERT INTO users (username, email, password) VALUES (?, ?, ?)',
                (username, email, hashed_password)
            )
            conn.commit()
            
            user_id = cursor.lastrowid
            user_obj = User(user_id, username, email)
            login_user(user_obj)
            
            flash('Account created successfully!', 'success')
            return redirect(url_for('dashboard'))
        except sqlite3.IntegrityError as e:
            conn.rollback()
            if 'username' in str(e):
                flash('Username already exists', 'danger')
            elif 'email' in str(e):
                flash('Email already registered', 'danger')
            else:
                flash('Registration failed. Please try again.', 'danger')
            return redirect(url_for('register'))
        finally:
            conn.close()

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        conn = get_db_connection()
        user = conn.execute(
            'SELECT * FROM users WHERE username = ?', 
            (username,)
        ).fetchone()
        conn.close()

        if user and bcrypt.check_password_hash(user['password'], password):
            user_obj = User(user['id'], user['username'], user['email'])
            login_user(user_obj)
            
            # Update last login time
            conn = get_db_connection()
            conn.execute(
                'UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?',
                (user['id'],))
            conn.commit()
            conn.close()
            
            flash(f'Welcome back, {username}!', 'success')
            next_page = request.args.get('next')
            return redirect(next_page or url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')

    return render_template('login.html')

@app.route('/reports')
@login_required
def view_reports():
    try:
        # Get all report files from the results folder
        report_files = []
        for filename in os.listdir(app.config['RESULTS_FOLDER']):
            if filename.endswith('.pdf') or filename.endswith('.xlsx'):
                report_files.append({
                    'filename': filename,
                    'created_time': datetime.fromtimestamp(
                        os.path.getmtime(os.path.join(app.config['RESULTS_FOLDER'], filename)))
                })
        
        # Sort by creation time (newest first)
        report_files.sort(key=lambda x: x['created_time'], reverse=True)
        
        return render_template('reports_list.html', 
                            username=current_user.username,
                            reports=report_files)
    except Exception as e:
        app.logger.error(f"Error listing reports: {str(e)}")
        flash('Error loading reports', 'danger')
        return redirect(url_for('dashboard'))

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out successfully', 'info')
    return redirect(url_for('landing'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', username=current_user.username)

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected', 'danger')
            return redirect(request.url)
        
        if not allowed_file(file.filename):
            flash('Only CSV files are allowed', 'danger')
            return redirect(request.url)
            
        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            processed_data = process_network_sessions(filepath)
            
            if processed_data is None:
                flash('Error processing the uploaded file', 'danger')
                return redirect(request.url)
            
            pie_chart = generate_malicious_traffic_pie(processed_data)
            malicious_traffic = processed_data[processed_data['is_malicious_port'] == 1]
            
            if malicious_traffic.empty:
                stats = generate_general_statistics(processed_data)
                
                preprocessed_data = preprocess_data(processed_data)
                if preprocessed_data is None:
                    flash('Error preprocessing data', 'danger')
                    return redirect(request.url)
                
                results_df, confusion_matrices, _, _, _ = modeling_main(preprocessed_data)
                
                base_report_name = f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                report_files = generate_reports(
                    processed_data,
                    results_df,
                    {'total_malicious': 0, 'top_ports': {}, 'top_ips': {}},
                    confusion_matrices,
                    base_report_name
                )
                
                return render_template('no_malicious.html',
                                    username=current_user.username,
                                    pie_chart=pie_chart,
                                    stats=stats,
                                    report_files=report_files)
            else:
                malicious_summary = {
                    'total_malicious': len(malicious_traffic),
                    'top_ports': dict(malicious_traffic['dest_port'].value_counts().head().items()),
                    'top_ips': dict(malicious_traffic['Source'].value_counts().head().items())
                }
                
                preprocessed_data = preprocess_data(processed_data)
                if preprocessed_data is None:
                    flash('Error preprocessing data', 'danger')
                    return redirect(request.url)
                
                results_df, confusion_matrices, _, _, _ = modeling_main(preprocessed_data)
                if results_df is None:
                    flash('Error in model training', 'danger')
                    return redirect(request.url)
                
                base_report_name = f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                report_files = generate_reports(
                    processed_data, 
                    results_df, 
                    malicious_summary, 
                    confusion_matrices, 
                    base_report_name
                )
                
                if not report_files:
                    flash('Error generating reports', 'danger')
                    return redirect(request.url)
                
                cm_images = generate_confusion_matrices(confusion_matrices)
                results_html = results_df.to_html(
                    classes='table table-striped', 
                    index=False,
                    float_format='{:,.4f}'.format
                )
                
                return render_template('results.html',
                                    username=current_user.username,
                                    pie_chart=pie_chart,
                                    malicious_summary=malicious_summary,
                                    results_html=results_html,
                                    cm_images=cm_images,
                                    report_files=report_files)
        
        except Exception as e:
            app.logger.error(f"Error processing file: {str(e)}")
            flash('An error occurred while processing your file', 'danger')
            return redirect(request.url)
    
    return render_template('upload.html', username=current_user.username)

@app.route('/download/<filename>')
@login_required
def download_result(filename):
    try:
        return send_from_directory(
            app.config['RESULTS_FOLDER'],
            filename,
            as_attachment=True,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' 
            if filename.endswith('.xlsx') else 'application/pdf'
        )
    except FileNotFoundError:
        abort(404)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)