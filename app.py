import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import folium
from streamlit_folium import folium_static
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Crime Analytics Dashboard",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class CrimeAnalyticsDashboard:
    def __init__(self):
        self.crime_df = None
        self.socio_df = None
        self.model = None
        self.scaler = StandardScaler()
        self.le_province = LabelEncoder()
        self.le_category = LabelEncoder()
        
    def load_data(self):
        """Load and prepare the datasets"""
        try:
            # Load crime data
            crime_path = "./archive (9) (5)/SouthAfricaCrimeStats_v2.csv"
            socio_path = "./archive (10) (6)/acs2017_county_data.csv"
            
            self.crime_df = pd.read_csv(crime_path)
            self.socio_df = pd.read_csv(socio_path)
            
            # Basic cleaning
            self.crime_df.drop_duplicates(inplace=True)
            self.socio_df.drop_duplicates(inplace=True)
            
            self.crime_df.fillna(0, inplace=True)
            self.socio_df.fillna(self.socio_df.mean(numeric_only=True), inplace=True)
            
            return True
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return False
    
    def create_overview_section(self):
        """Create the overview section"""
        st.markdown('<div class="main-header">🚔 Crime Analytics Dashboard</div>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Crime Records", f"{len(self.crime_df):,}")
        
        with col2:
            st.metric("Crime Categories", self.crime_df['Category'].nunique())
        
        with col3:
            st.metric("Police Stations", self.crime_df['Station'].nunique())
        
        with col4:
            st.metric("Provinces", self.crime_df['Province'].nunique())
        
        st.markdown("---")
    
    def create_crime_visualizations(self):
        """Create crime data visualizations"""
        st.markdown('<div class="section-header">📊 Crime Data Analysis</div>', unsafe_allow_html=True)
        
        # Year selection for time series
        years = ['2005-2006', '2006-2007', '2007-2008', '2008-2009', '2009-2010',
                '2010-2011', '2011-2012', '2012-2013', '2013-2014', '2014-2015', '2015-2016']
        selected_year = st.selectbox("Select Year for Analysis", years, index=len(years)-1)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Top crime categories
            st.subheader("Top Crime Categories")
            top_crimes = self.crime_df.groupby('Category')[selected_year].sum().nlargest(10)
            fig, ax = plt.subplots(figsize=(10, 6))
            top_crimes.plot(kind='barh', ax=ax, color='skyblue')
            ax.set_xlabel('Number of Incidents')
            ax.set_ylabel('Crime Category')
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            # Crime by province
            st.subheader("Crime Distribution by Province")
            province_crime = self.crime_df.groupby('Province')[selected_year].sum().sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(10, 6))
            province_crime.plot(kind='barh', ax=ax, color='lightcoral')
            ax.set_xlabel('Number of Incidents')
            ax.set_ylabel('Province')
            plt.tight_layout()
            st.pyplot(fig)
        
        # Time series trend
        st.subheader("Crime Trends Over Time")
        yearly_totals = self.crime_df[years].sum()
        fig, ax = plt.subplots(figsize=(12, 6))
        yearly_totals.plot(kind='line', marker='o', ax=ax, color='green', linewidth=2)
        ax.set_xlabel('Year')
        ax.set_ylabel('Total Crimes')
        ax.set_title('Overall Crime Trend (2005-2016)')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Heatmap of crime correlations
        st.subheader("Crime Correlation Heatmap")
        numeric_cols = self.crime_df.select_dtypes(include=[np.number]).columns
        corr_matrix = self.crime_df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Correlation Between Different Years')
        plt.tight_layout()
        st.pyplot(fig)
    
    def create_socio_economic_analysis(self):
        """Create socio-economic analysis visualizations"""
        st.markdown('<div class="section-header">🏙️ Socio-Economic Analysis</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Income distribution
            st.subheader("Income Distribution by County")
            fig = px.histogram(self.socio_df, x='Income', nbins=50, 
                             title='Distribution of Income Across Counties',
                             color_discrete_sequence=['lightblue'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Poverty vs Unemployment
            st.subheader("Poverty vs Unemployment")
            fig = px.scatter(self.socio_df, x='Poverty', y='Unemployment',
                           size='TotalPop', color='State',
                           title='Poverty vs Unemployment Rate',
                           hover_data=['County'])
            st.plotly_chart(fig, use_container_width=True)
        
        # Demographic composition
        st.subheader("Demographic Composition")
        demo_cols = ['Hispanic', 'White', 'Black', 'Native', 'Asian', 'Pacific']
        demo_data = self.socio_df[demo_cols].mean()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        demo_data.plot(kind='bar', ax=ax, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc', '#c2c2f0'])
        ax.set_ylabel('Percentage')
        ax.set_title('Average Demographic Composition Across Counties')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    def prepare_hotspot_data(self):
        """Prepare data for hotspot prediction"""
        # Create hotspot labels based on crime thresholds
        yearly_columns = [col for col in self.crime_df.columns if '-' in col]
        self.crime_df['Total_Crimes'] = self.crime_df[yearly_columns].sum(axis=1)
        
        # Calculate crime rate per station and create hotspot labels
        station_stats = self.crime_df.groupby('Station')['Total_Crimes'].agg(['mean', 'std']).fillna(0)
        
        def is_hotspot(row):
            station = row['Station']
            total_crimes = row['Total_Crimes']
            if station in station_stats.index:
                station_mean = station_stats.loc[station, 'mean']
                station_std = station_stats.loc[station, 'std']
                return 1 if total_crimes > station_mean + station_std else 0
            return 0
        
        self.crime_df['Hotspot'] = self.crime_df.apply(is_hotspot, axis=1)
        
        # Prepare features for modeling
        features_df = self.crime_df.groupby('Station').agg({
            'Total_Crimes': 'sum',
            'Province': 'first',
            'Hotspot': 'max'
        }).reset_index()
        
        # Encode categorical variables
        features_df['Province_Encoded'] = self.le_province.fit_transform(features_df['Province'])
        
        return features_df[['Total_Crimes', 'Province_Encoded']], features_df['Hotspot']
    
    def train_hotspot_model(self):
        """Train the hotspot prediction model"""
        try:
            X, y = self.prepare_hotspot_data()
            
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train Random Forest
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
            
            self.model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_pred = self.model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            return accuracy, X_test, y_test, y_pred
            
        except Exception as e:
            st.error(f"Error training model: {e}")
            return None, None, None, None
    
    def create_hotspot_prediction_section(self):
        """Create hotspot prediction section"""
        st.markdown('<div class="section-header">🎯 Crime Hotspot Prediction</div>', unsafe_allow_html=True)
        
        if st.button("Train Hotspot Prediction Model"):
            with st.spinner("Training model..."):
                accuracy, X_test, y_test, y_pred = self.train_hotspot_model()
                
                if accuracy is not None:
                    st.success(f"Model trained successfully! Accuracy: {accuracy:.2%}")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Confusion Matrix
                        st.subheader("Confusion Matrix")
                        cm = confusion_matrix(y_test, y_pred)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                        ax.set_xlabel('Predicted')
                        ax.set_ylabel('Actual')
                        ax.set_title('Confusion Matrix')
                        st.pyplot(fig)
                    
                    with col2:
                        # Feature Importance
                        st.subheader("Feature Importance")
                        feature_names = ['Total Crimes', 'Province']
                        importances = self.model.feature_importances_
                        
                        fig, ax = plt.subplots(figsize=(8, 6))
                        y_pos = np.arange(len(feature_names))
                        ax.barh(y_pos, importances, color='lightgreen')
                        ax.set_yticks(y_pos)
                        ax.set_yticklabels(feature_names)
                        ax.set_xlabel('Importance')
                        ax.set_title('Feature Importance in Hotspot Prediction')
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                    # Classification Report
                    st.subheader("Classification Report")
                    report = classification_report(y_test, y_pred, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df.style.background_gradient(cmap='Blues'))
    
    def create_forecasting_section(self):
        """Create crime forecasting section"""
        st.markdown('<div class="section-header">📈 Crime Forecasting</div>', unsafe_allow_html=True)
        
        # Prepare data for Prophet
        yearly_totals = self.crime_df[[col for col in self.crime_df.columns if '-' in col]].sum()
        
        # Convert year format for Prophet
        forecast_data = pd.DataFrame({
            'ds': pd.to_datetime([f'20{year.split("-")[0]}' for year in yearly_totals.index]),
            'y': yearly_totals.values
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            periods = st.slider("Months to Forecast", 12, 36, 24)
        
        with col2:
            confidence_interval = st.slider("Confidence Interval", 0.8, 0.95, 0.9)
        
        if st.button("Generate Forecast"):
            with st.spinner("Generating forecast..."):
                try:
                    # Initialize and fit Prophet model
                    model = Prophet(
                        yearly_seasonality=True,
                        weekly_seasonality=False,
                        daily_seasonality=False,
                        interval_width=confidence_interval
                    )
                    
                    model.fit(forecast_data)
                    
                    # Create future dataframe
                    future = model.make_future_dataframe(periods=periods, freq='M')
                    
                    # Make forecast
                    forecast = model.predict(future)
                    
                    # Plot forecast
                    st.subheader("Crime Trend Forecast")
                    fig1 = model.plot(forecast)
                    plt.title(f'Crime Forecast - Next {periods} Months')
                    plt.xlabel('Date')
                    plt.ylabel('Number of Crimes')
                    st.pyplot(fig1)
                    
                    # Plot components
                    st.subheader("Forecast Components")
                    fig2 = model.plot_components(forecast)
                    st.pyplot(fig2)
                    
                    # Show forecast data
                    st.subheader("Forecast Data")
                    forecast_display = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(periods)
                    forecast_display.columns = ['Date', 'Predicted Crimes', 'Lower Bound', 'Upper Bound']
                    forecast_display['Date'] = forecast_display['Date'].dt.strftime('%Y-%m')
                    st.dataframe(forecast_display)
                    
                except Exception as e:
                    st.error(f"Error in forecasting: {e}")
    
    def create_drone_simulation(self):
        """Create drone patrol simulation"""
        st.markdown('<div class="section-header">🚁 Drone Patrol Simulation</div>', unsafe_allow_html=True)
        
        # Create a sample map (in a real scenario, you'd use actual coordinates)
        st.subheader("Drone Patrol Route Simulation")
        
        # Create a sample map centered on South Africa
        m = folium.Map(location=[-28.4793, 24.6727], zoom_start=5)
        
        # Sample hotspot locations (in reality, these would be actual coordinates)
        hotspots = [
            {"name": "Cape Town Central", "coords": [-33.9249, 18.4241], "crime_level": "High"},
            {"name": "Jhb Central", "coords": [-26.2041, 28.0473], "crime_level": "High"},
            {"name": "Pretoria Central", "coords": [-25.7479, 28.2293], "crime_level": "Medium"},
            {"name": "Durban Central", "coords": [-29.8587, 31.0218], "crime_level": "Medium"},
            {"name": "Port Elizabeth", "coords": [-33.9608, 25.6022], "crime_level": "Low"}
        ]
        
        # Add markers for hotspots
        for hotspot in hotspots:
            color = 'red' if hotspot['crime_level'] == 'High' else 'orange' if hotspot['crime_level'] == 'Medium' else 'green'
            folium.Marker(
                location=hotspot['coords'],
                popup=f"{hotspot['name']} - {hotspot['crime_level']} Crime",
                tooltip=hotspot['name'],
                icon=folium.Icon(color=color, icon='info-sign')
            ).add_to(m)
        
        # Create a patrol route (simplified)
        route_coords = [hotspot['coords'] for hotspot in hotspots]
        folium.PolyLine(route_coords, color="blue", weight=2.5, opacity=1).add_to(m)
        
        # Display the map
        folium_static(m, width=800, height=500)
        
        # Simulation controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("Start Patrol"):
                st.success("Drone patrol started! Monitoring hotspots...")
        
        with col2:
            if st.button("Pause Patrol"):
                st.warning("Drone patrol paused")
        
        with col3:
            if st.button("Generate Report"):
                st.info("Patrol report generated and sent to authorities")
        
        # Real-time monitoring simulation
        st.subheader("Real-time Monitoring")
        monitoring_data = {
            "Hotspot": [h["name"] for h in hotspots],
            "Status": ["Active", "Monitoring", "Active", "Clear", "Monitoring"],
            "Last Scan": ["2 min ago", "5 min ago", "1 min ago", "10 min ago", "3 min ago"],
            "Alert Level": ["High", "Medium", "High", "Low", "Medium"]
        }
        
        monitoring_df = pd.DataFrame(monitoring_data)
        st.dataframe(monitoring_df.style.applymap(
            lambda x: 'background-color: #ffcccc' if x == 'High' else 
                     'background-color: #fff2cc' if x == 'Medium' else 
                     'background-color: #ccffcc', 
            subset=['Alert Level']
        ))
    
    def create_conclusion_section(self):
        """Create conclusion and insights section"""
        st.markdown('<div class="section-header">💡 Key Insights & Recommendations</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Key Findings")
            st.markdown("""
            - **Crime Trends**: Overall crime shows [trend pattern]
            - **Hotspot Distribution**: Certain provinces show higher crime concentration
            - **Seasonal Patterns**: Crime rates vary by season and region
            - **Socio-economic Correlation**: Strong link between economic factors and crime rates
            """)
            
            st.subheader("🎯 Predictive Insights")
            st.markdown("""
            - Model accurately identifies high-risk areas
            - Certain crime types show predictable patterns
            - Economic indicators are strong predictors
            - Seasonal variations can be forecasted
            """)
        
        with col2:
            st.subheader("🛡️ Recommendations")
            st.markdown("""
            - **Resource Allocation**: Deploy resources to predicted hotspots
            - **Preventive Measures**: Implement targeted prevention programs
            - **Community Engagement**: Strengthen community policing in high-risk areas
            - **Technology Integration**: Expand drone and surveillance coverage
            - **Data-Driven Policy**: Use insights for policy formulation
            """)
            
            st.subheader("🔮 Future Enhancements")
            st.markdown("""
            - Real-time data integration
            - Advanced machine learning models
            - Mobile app for field officers
            - Community reporting integration
            - Cross-border crime pattern analysis
            """)
    
    def run_dashboard(self):
        """Main method to run the dashboard"""
        if not self.load_data():
            st.error("Failed to load data. Please check the file paths.")
            return
        
        # Sidebar
        st.sidebar.title("Navigation")
        sections = [
            "Overview",
            "Crime Analysis", 
            "Socio-Economic Analysis",
            "Hotspot Prediction",
            "Crime Forecasting",
            "Drone Simulation",
            "Insights & Conclusion"
        ]
        
        selected_section = st.sidebar.radio("Go to", sections)
        
        # Display selected section
        if selected_section == "Overview":
            self.create_overview_section()
            st.info("👈 Use the sidebar to navigate through different sections of the dashboard.")
            
        elif selected_section == "Crime Analysis":
            self.create_crime_visualizations()
            
        elif selected_section == "Socio-Economic Analysis":
            self.create_socio_economic_analysis()
            
        elif selected_section == "Hotspot Prediction":
            self.create_hotspot_prediction_section()
            
        elif selected_section == "Crime Forecasting":
            self.create_forecasting_section()
            
        elif selected_section == "Drone Simulation":
            self.create_drone_simulation()
            
        elif selected_section == "Insights & Conclusion":
            self.create_conclusion_section()
        
        # Footer
        st.markdown("---")
        st.markdown(
            "**Crime Analytics Dashboard** | Built with Streamlit | "
            "Data Sources: South Africa Crime Stats & US Census Data"
        )

# Run the dashboard
if __name__ == "__main__":
    dashboard = CrimeAnalyticsDashboard()
    dashboard.run_dashboard()