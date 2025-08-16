import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

st.set_page_config(page_title="Driving Behavior Dashboard", layout="wide")

# Title and Branding
st.title('🚗 BITS Driving Behavior Analysis Dashboard')
st.markdown("#### Powered by Machine Learning and Deep Learning Models, Developed by Prafull Sharma")
st.markdown("---")

# Session for Upload Time
if 'last_uploaded' not in st.session_state:
    st.session_state.last_uploaded = None

uploaded_file = st.file_uploader("📂 Upload your Driving Data CSV", type=["csv"])

if uploaded_file is not None:
    st.session_state.last_uploaded = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = pd.read_csv(uploaded_file)

    # Sidebar Navigation
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/6025/6025931.png", width=120)
    st.sidebar.success(f"Last Upload: {st.session_state.last_uploaded}")
    st.sidebar.markdown("## Navigation")

    option = st.sidebar.selectbox('Select Analysis',
                                  ['🏠 Home Page',
                                   '📊 Vehicle Health Summary',
                                   '🛠️ Predict Retrofit',
                                   '🧹 View Raw Data',
                                   '📈 Health Score Distribution',
                                   '🛣️ Driving Modes (HMM)',
                                   '🔧 Retrofit Recommendations',
                                   '📉 Speed vs Time',
                                   '🗺️ Trip Map Placeholder',
                                   '💬 Comments/Feedback'])

    # Home Page
    if option == '🏠 Home Page':
        st.header('Welcome to the Driving Analysis Dashboard')
        st.markdown("""
            This dashboard uses advanced machine learning, deep learning and probabilistic models
            to understand driving behavior, predict maintenance needs, and provide retrofit suggestions.
            \n\nNavigate through the options from the sidebar to explore!
            """)

    # Vehicle Health Summary
    elif option == '📊 Vehicle Health Summary':
        if 'Health_Score' in df.columns:
            st.subheader('Vehicle Health Summary')
            avg_health = df['Health_Score'].mean()
            st.metric(label="🚗 Average Health Score", value=f"{avg_health:.2f}")
            st.metric(label="🏎️ Maximum Speed (km/h)", value=df['Speed (km/h)'].max())
            st.metric(label="⚡ Average Acceleration (m/s²)", value=f"{df['Acceleration (m/s²)'].mean():.2f}")
        else:
            st.warning('Health_Score column not found.')

    # Predict Retrofit Section (NEW real version!)
    elif option == '🛠️ Predict Retrofit':
        st.subheader('🔮 Predict Retrofit Need (Smart Version)')

        if 'Health_Score' in df.columns:
            selected_rows = st.multiselect('Select Row Indices to Predict (multiple allowed)', options=df.index.tolist())

            if selected_rows:
                pred_results = []

                for idx in selected_rows:
                    row = df.iloc[idx]
                    health = row['Health_Score']
                    speed = row['Speed (km/h)']
                    jerk = row['Jerk (m/s³)']

                    # Logic
                    if health < 0.5:
                        prediction = "Retrofit Recommended Immediately"
                    elif health >= 0.5 and health < 0.8:
                        prediction = "Monitor Health: Retrofit in 1 year"
                    else:
                        if speed > 100 and jerk > 2.5:
                            prediction = "Monitor Health: Retrofit in 6 months"
                        else:
                            prediction = "No Retrofit Needed"

                    pred_results.append({
                        'Row': idx,
                        'Health Score': f"{health:.2f}",
                        'Speed (km/h)': f"{speed:.2f}",
                        'Jerk (m/s³)': f"{jerk:.2f}",
                        'Prediction': prediction
                    })

                # Show Results
                pred_df = pd.DataFrame(pred_results)
                st.dataframe(pred_df)
            else:
                st.info('Please select at least one row to predict.')
        else:
            st.warning('Health_Score column not found.')

    # View Raw Data
    elif option == '🧹 View Raw Data':
        st.subheader('Raw Driving Data')
        st.dataframe(df)

    # Health Score Distribution
    elif option == '📈 Health Score Distribution':
        st.subheader('Health Score Distribution')
        if 'Health_Score' in df.columns:
            fig, ax = plt.subplots()
            sns.histplot(df['Health_Score'], bins=30, kde=True, ax=ax)
            st.pyplot(fig)
        else:
            st.warning('Health_Score column not found.')

    # Driving Modes (HMM)
    elif option == '🛣️ Driving Modes (HMM)':
        st.subheader('Driving Modes (Hidden Markov Model)')
        if 'Driving_Mode' in df.columns:
            fig, ax = plt.subplots()
            sns.countplot(x='Driving_Mode', data=df, palette='Set2', ax=ax)
            st.pyplot(fig)
        else:
            st.warning('Driving_Mode column not found.')

    # Retrofit Recommendations Summary
    elif option == '🔧 Retrofit Recommendations':
        st.subheader('Retrofit Recommendations Summary')
        if 'Retrofit_Recommendation' in df.columns:
            st.write(df['Retrofit_Recommendation'].value_counts())
        else:
            st.warning('Retrofit_Recommendation column not found.')

    # Speed vs Time
    elif option == '📉 Speed vs Time':
        st.subheader('Speed Over Time')
        if 'UTC Time' in df.columns and 'Speed (km/h)' in df.columns:
            fig, ax = plt.subplots()
            ax.plot(df['UTC Time'], df['Speed (km/h)'])
            ax.set_xlabel('UTC Time')
            ax.set_ylabel('Speed (km/h)')
            st.pyplot(fig)
        else:
            st.warning('UTC Time or Speed (km/h) not found.')

    # Map Placeholder
    elif option == '🗺️ Trip Map Placeholder':
        st.subheader('🗺️ Trip Map View (Coming Soon)')
        st.info('This feature will plot the trip based on GPS coordinates when available.')

    # Comments/Feedback Section
    elif option == '💬 Comments/Feedback':
        st.subheader('💬 Enter Your Feedback')
        feedback = st.text_area('Share your thoughts about this dashboard:')
        if st.button('Submit Feedback'):
            st.success('✅ Thanks for your feedback!')

else:
    st.info('👆 Please upload a CSV file to proceed.')

st.markdown("---")
st.markdown("🚀 Built for Driving Behavior Analysis Project - 2025")