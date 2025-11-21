"""
Lead Scoring Model for Rental CRM Leads - Streamlit App
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(page_title="Lead Scoring Model", layout="wide", page_icon="📊")

# Title and description
st.title("🎯 Rental CRM Lead Scoring Model")
st.markdown("---")


def create_features(df):
    """Create meaningful features from the existing dataset columns"""
    df = df.copy()
    
    # 1. Budget Features
    df['budget_range'] = df['budget_max'] - df['budget_min']
    df['budget_mid'] = (df['budget_min'] + df['budget_max']) / 2
    df['budget_flexibility'] = df['budget_range'] / (df['budget_mid'] + 1)
    df['budget_mid_norm'] = (df['budget_mid'] - df['budget_mid'].min()) / (df['budget_mid'].max() - df['budget_mid'].min())
    df['budget_range_norm'] = (df['budget_range'] - df['budget_range'].min()) / (df['budget_range'].max() - df['budget_range'].min())
    
    # 2. Area Features
    area_freq = df['preferred_area'].value_counts(normalize=True)
    df['area_popularity'] = df['preferred_area'].map(area_freq)
    df['area_tier'] = pd.cut(df['area_popularity'], 
                            bins=[0, 0.02, 0.04, 1.0], 
                            labels=['Low', 'Medium', 'High'])
    
    # 3. User Type Features
    user_type_mapping = {
        'Family': 3,
        'Working Professionals': 2,
        'Bachelor': 1,
        'Company Guest': 2
    }
    df['user_type_score'] = df['user_type'].map(user_type_mapping).fillna(1)
    
    # 4. BHK Features
    df['bhk_score'] = df['bhk'] / 3.0
    
    # 5. Move-in Time Features
    move_in_mapping = {
        'Immediate': 4,
        'Within 15 Days': 3,
        '1 Month': 2,
        '2 Months': 1
    }
    df['move_in_urgency'] = df['move_in_time'].map(move_in_mapping).fillna(1)
    
    # 6. Source Features
    source_mapping = {
        'Referral': 4,
        'Website': 3,
        'WhatsApp': 3,
        'Facebook': 2,
        'Instagram': 2,
        'Google Ads': 1
    }
    df['source_quality'] = df['source'].map(source_mapping).fillna(1)
    
    # 7. Composite Features
    df['lead_quality_score'] = (
        0.3 * df['budget_mid_norm'] +
        0.2 * df['area_popularity'] +
        0.2 * df['user_type_score'] / 3.0 +
        0.1 * df['bhk_score'] +
        0.1 * df['move_in_urgency'] / 4.0 +
        0.1 * df['source_quality'] / 4.0
    )
    
    return df


def create_target_variable(df):
    """Create a target variable based on lead quality indicators"""
    df = df.copy()
    
    high_budget = df['budget_mid'] > df['budget_mid'].quantile(0.6)
    popular_area = df['area_popularity'] > df['area_popularity'].quantile(0.6)
    urgent_move = df['move_in_urgency'] >= 3
    good_source = df['source_quality'] >= 3
    family_or_working = df['user_type'].isin(['Family', 'Working Professionals'])
    
    df['is_high_quality'] = (
        (high_budget.astype(int) + 
         popular_area.astype(int) + 
         urgent_move.astype(int) + 
         good_source.astype(int) + 
         family_or_working.astype(int)) >= 3
    ).astype(int)
    
    return df


def get_feature_importance(model, categorical_cols):
    """Get feature importance from the model"""
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        importances = model.named_steps['classifier'].feature_importances_
    else:
        return None
    
    preprocessor = model.named_steps['preprocessor']
    num_features = preprocessor.named_transformers_['num'].named_steps['scaler'].get_feature_names_out()
    cat_features = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_cols)
    all_features = np.concatenate([num_features, cat_features])
    
    importance_df = pd.DataFrame({
        'feature': all_features,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df


# File uploader
uploaded_file = st.file_uploader("📁 Upload your Excel file (5000_rental_crm_leads.xlsx)", type=['xlsx', 'xls'])

if uploaded_file is not None:
    try:
        # Load data
        with st.spinner("Loading data..."):
            df = pd.read_excel(uploaded_file)
        
        # Display dataset info
        st.success(f"✅ Data loaded successfully! Shape: {df.shape}")
        
        # Show data preview
        with st.expander("📊 View Dataset Preview"):
            st.write("**First 10 rows:**")
            st.dataframe(df.head(10))
            st.write("**Dataset Info:**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Rows", df.shape[0])
            col2.metric("Total Columns", df.shape[1])
            col3.metric("Missing Values", df.isnull().sum().sum())
        
        # Process button
        if st.button("🚀 Run Lead Scoring Model", type="primary"):
            with st.spinner("Processing... This may take a moment."):
                
                # Feature Engineering
                df_featured = create_features(df)
                df_featured = create_target_variable(df_featured)
                
                # Prepare features
                feature_cols = [
                    'budget_mid_norm', 'budget_range_norm', 'budget_flexibility',
                    'area_popularity', 'user_type_score', 'bhk_score',
                    'move_in_urgency', 'source_quality', 'lead_quality_score',
                    'source', 'preferred_area', 'user_type', 'area_tier'
                ]
                
                X = df_featured[feature_cols].copy()
                y = df_featured['is_high_quality'].copy()
                
                # Display target distribution
                st.markdown("### 📈 Target Variable Distribution")
                col1, col2 = st.columns(2)
                target_counts = y.value_counts()
                col1.metric("Low Quality Leads", target_counts[0])
                col2.metric("High Quality Leads", target_counts[1])
                st.info(f"High-quality leads: {y.mean():.2%}")
                
                # Preprocessing
                numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
                categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
                
                numerical_transformer = Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler())
                ])
                
                categorical_transformer = Pipeline([
                    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
                ])
                
                preprocessor = ColumnTransformer(
                    transformers=[
                        ('num', numerical_transformer, numerical_cols),
                        ('cat', categorical_transformer, categorical_cols)
                    ]
                )
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.25, random_state=42, stratify=y
                )
                
                st.markdown("### 🔄 Data Split")
                col1, col2 = st.columns(2)
                col1.metric("Training Set", X_train.shape[0])
                col2.metric("Test Set", X_test.shape[0])
                
                # Train models
                st.markdown("### 🤖 Model Training")
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # RandomForest
                status_text.text("Training RandomForest model...")
                progress_bar.progress(25)
                rf_model = Pipeline([
                    ('preprocessor', preprocessor),
                    ('classifier', RandomForestClassifier(
                        n_estimators=200, max_depth=10, random_state=42, class_weight='balanced'
                    ))
                ])
                rf_model.fit(X_train, y_train)
                progress_bar.progress(50)
                
                # XGBoost
                status_text.text("Training XGBoost model...")
                xgb_model = Pipeline([
                    ('preprocessor', preprocessor),
                    ('classifier', XGBClassifier(
                        n_estimators=200, max_depth=6, learning_rate=0.1, 
                        random_state=42, eval_metric='logloss'
                    ))
                ])
                xgb_model.fit(X_train, y_train)
                progress_bar.progress(75)
                
                # Evaluate models
                status_text.text("Evaluating models...")
                
                rf_pred = rf_model.predict(X_test)
                rf_proba = rf_model.predict_proba(X_test)[:, 1]
                rf_auc = roc_auc_score(y_test, rf_proba)
                rf_acc = accuracy_score(y_test, rf_pred)
                
                xgb_pred = xgb_model.predict(X_test)
                xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
                xgb_auc = roc_auc_score(y_test, xgb_proba)
                xgb_acc = accuracy_score(y_test, xgb_pred)
                
                progress_bar.progress(100)
                status_text.text("✅ Training complete!")
                
                # Display model performance
                st.markdown("### 📊 Model Performance")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**RandomForest**")
                    st.metric("Accuracy", f"{rf_acc:.4f}")
                    st.metric("ROC AUC", f"{rf_auc:.4f}")
                
                with col2:
                    st.markdown("**XGBoost**")
                    st.metric("Accuracy", f"{xgb_acc:.4f}")
                    st.metric("ROC AUC", f"{xgb_auc:.4f}")
                
                # Select best model
                if xgb_auc > rf_auc:
                    best_model = xgb_model
                    best_model_name = "XGBoost"
                    best_auc = xgb_auc
                else:
                    best_model = rf_model
                    best_model_name = "RandomForest"
                    best_auc = rf_auc
                
                st.success(f"🏆 Best Model: **{best_model_name}** (AUC: {best_auc:.4f})")
                
                # Classification reports
                with st.expander("📋 View Detailed Classification Reports"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**RandomForest Report**")
                        st.text(classification_report(y_test, rf_pred))
                    with col2:
                        st.markdown("**XGBoost Report**")
                        st.text(classification_report(y_test, xgb_pred))
                
                # Feature Importance
                st.markdown("### 🔍 Feature Importance")
                rf_importance = get_feature_importance(rf_model, categorical_cols)
                xgb_importance = get_feature_importance(xgb_model, categorical_cols)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**RandomForest Top 10 Features**")
                    st.dataframe(rf_importance.head(10), use_container_width=True)
                
                with col2:
                    st.markdown("**XGBoost Top 10 Features**")
                    st.dataframe(xgb_importance.head(10), use_container_width=True)
                
                # Generate lead scores
                st.markdown("### 🎯 Lead Scoring Results")
                all_scores = best_model.predict_proba(X)[:, 1]
                df_featured['lead_score'] = (all_scores * 100).round(1)
                
                df_featured['lead_category'] = pd.cut(
                    df_featured['lead_score'],
                    bins=[0, 40, 70, 100],
                    labels=['Cold', 'Warm', 'Hot']
                )
                
                # Display lead distribution
                lead_dist = df_featured['lead_category'].value_counts()
                col1, col2, col3 = st.columns(3)
                col1.metric("🥶 Cold Leads", lead_dist.get('Cold', 0))
                col2.metric("🌡️ Warm Leads", lead_dist.get('Warm', 0))
                col3.metric("🔥 Hot Leads", lead_dist.get('Hot', 0))
                
                # Top leads
                st.markdown("### 🌟 Top 20 Leads by Score")
                top_leads = df_featured.sort_values('lead_score', ascending=False).head(20)
                display_cols = ['lead_id', 'name', 'phone', 'preferred_area', 'budget_mid', 
                               'bhk', 'user_type', 'lead_score', 'lead_category']
                st.dataframe(top_leads[display_cols], use_container_width=True)
                
                # Download results
                st.markdown("### 💾 Download Results")
                
                # Prepare download data
                output_cols = ['lead_id', 'name', 'phone', 'source', 'budget_min', 'budget_max', 
                              'preferred_area', 'bhk', 'user_type', 'move_in_time', 
                              'lead_score', 'lead_category']
                download_df = df_featured[output_cols].copy()
                
                # Convert to CSV
                csv = download_df.to_csv(index=False)
                
                st.download_button(
                    label="📥 Download All Scored Leads (CSV)",
                    data=csv,
                    file_name="lead_scoring_results.csv",
                    mime="text/csv"
                )
                
                # Download top leads
                top_csv = top_leads[output_cols].to_csv(index=False)
                st.download_button(
                    label="📥 Download Top 20 Leads (CSV)",
                    data=top_csv,
                    file_name="top_20_leads.csv",
                    mime="text/csv"
                )
                
    except Exception as e:
        st.error(f"❌ An error occurred: {str(e)}")
        st.exception(e)
else:
    st.info("👆 Please upload an Excel file to get started!")
    
    # Show sample data format
    with st.expander("ℹ️ Expected Data Format"):
        st.markdown("""
        Your Excel file should contain the following columns:
        - `lead_id`: Unique identifier for each lead
        - `name`: Lead's name
        - `phone`: Contact number
        - `source`: Lead source (Facebook, Instagram, Website, etc.)
        - `budget_min`: Minimum budget
        - `budget_max`: Maximum budget
        - `preferred_area`: Preferred location
        - `bhk`: Number of bedrooms
        - `user_type`: Type of user (Family, Bachelor, etc.)
        - `move_in_time`: When they plan to move in
        """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Lead Scoring Model v1.0")
