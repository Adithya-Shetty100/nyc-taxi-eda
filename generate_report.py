"""
Generate PDF Report for NYC Taxi EDA Assignment.
Loads the sampled data, reproduces all key visualizations, and assembles them into a PDF report.
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import os
from fpdf import FPDF

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['figure.dpi'] = 150

PLOT_DIR = 'report_plots'
os.makedirs(PLOT_DIR, exist_ok=True)

DATA_DIR = '../Datasets and Dictionary/trip_records'
ZONES_PATH = '../Datasets and Dictionary/taxi_zones/taxi_zones.shp'

# ── Load Data ──────────────────────────────────────────────────────────────
print("Loading sampled data...")
df = pd.read_parquet('nyc_taxi_sampled_2023.parquet')
df.reset_index(drop=True, inplace=True)
df.drop(columns=['store_and_fwd_flag'], inplace=True, errors='ignore')

# Fix airport_fee
if 'airport_fee' in df.columns and 'Airport_fee' in df.columns:
    df['airport_fee'] = df['airport_fee'].fillna(0) + df['Airport_fee'].fillna(0)
    df.drop(columns=['Airport_fee'], inplace=True)

# Negatives
monetary_cols = ['fare_amount','extra','mta_tax','tip_amount','tolls_amount',
                 'improvement_surcharge','total_amount','congestion_surcharge','airport_fee']
for c in monetary_cols:
    df[c] = df[c].abs()

df = df[df['RatecodeID'] != 99]

# Missing values
mode_pass = df['passenger_count'].mode()[0]
df['passenger_count'].fillna(mode_pass, inplace=True)
df.loc[df['passenger_count'] == 0, 'passenger_count'] = mode_pass
df['RatecodeID'].fillna(df['RatecodeID'].mode()[0], inplace=True)
df['congestion_surcharge'].fillna(df['congestion_surcharge'].mode()[0], inplace=True)
df['airport_fee'].fillna(0, inplace=True)

# Outliers
df = df[df['passenger_count'] <= 6]
df = df[~((df['trip_distance'] < 0.1) & (df['fare_amount'] > 300))]
df = df[~((df['trip_distance'] == 0) & (df['fare_amount'] == 0) & (df['PULocationID'] != df['DOLocationID']))]
df = df[df['trip_distance'] <= 250]
df = df[df['payment_type'] != 0]
df = df[df['fare_amount'] <= 1000]
df = df[df['tpep_pickup_datetime'].dt.year == 2023]

# Derived columns
df['passenger_count'] = df['passenger_count'].astype(int)
df['RatecodeID'] = df['RatecodeID'].astype(int)
df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
df['pickup_day'] = df['tpep_pickup_datetime'].dt.day_name()
df['pickup_month'] = df['tpep_pickup_datetime'].dt.month
df['trip_duration'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60
df = df[(df['trip_duration'] > 0) & (df['trip_duration'] <= 180)]
df.reset_index(drop=True, inplace=True)

# Non-zero financial df
df_nz = df[(df['fare_amount'] > 0) & (df['total_amount'] > 0)].copy()
df_nz['quarter'] = df_nz['tpep_pickup_datetime'].dt.quarter

# Zones
zones = gpd.read_file(ZONES_PATH)
df_merged = df.merge(zones[['LocationID','zone','borough']], left_on='PULocationID', right_on='LocationID', how='left')
df_merged.rename(columns={'zone':'PU_zone','borough':'PU_borough'}, inplace=True)
df_merged.drop(columns=['LocationID'], inplace=True)
df_merged['is_weekend'] = df_merged['pickup_day'].isin(['Saturday','Sunday'])

# Trips per zone for map
trips_per_zone = df_merged.groupby('PULocationID').size().reset_index(name='trip_count')
zones_with_trips = zones.merge(trips_per_zone, left_on='LocationID', right_on='PULocationID', how='left')
zones_with_trips['trip_count'].fillna(0, inplace=True)

print(f"Data ready: {len(df)} rows")

day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
tier_order = ['Short (0-2 mi)','Medium (2-5 mi)','Long (5+ mi)']

def assign_tier(d):
    if d <= 2: return 'Short (0-2 mi)'
    elif d <= 5: return 'Medium (2-5 mi)'
    else: return 'Long (5+ mi)'

def savefig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    return path

# ── Generate All Plots ─────────────────────────────────────────────────────
print("Generating plots...")

# 1. Hourly pickups
hourly = df.groupby('pickup_hour').size()
fig, ax = plt.subplots(figsize=(10,5))
hourly.plot(kind='bar', color='steelblue', edgecolor='black', ax=ax)
ax.set_title('Distribution of Taxi Pickups by Hour of Day', fontsize=13, fontweight='bold')
ax.set_xlabel('Hour of Day'); ax.set_ylabel('Number of Pickups')
ax.set_xticklabels(range(24), rotation=0, fontsize=8)
plt.tight_layout()
p1 = savefig('01_hourly_pickups.png')

# 2. Daily pickups
daily = df.groupby('pickup_day').size().reindex(day_order)
fig, ax = plt.subplots(figsize=(10,5))
daily.plot(kind='bar', color='coral', edgecolor='black', ax=ax)
ax.set_title('Distribution of Taxi Pickups by Day of Week', fontsize=13, fontweight='bold')
ax.set_xlabel('Day'); ax.set_ylabel('Number of Pickups')
ax.set_xticklabels(day_order, rotation=30, fontsize=9)
plt.tight_layout()
p2 = savefig('02_daily_pickups.png')

# 3. Monthly pickups
monthly = df.groupby('pickup_month').size()
fig, ax = plt.subplots(figsize=(10,5))
monthly.plot(kind='bar', color='mediumseagreen', edgecolor='black', ax=ax)
ax.set_title('Distribution of Taxi Pickups by Month', fontsize=13, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Number of Pickups')
ax.set_xticklabels(month_labels, rotation=30, fontsize=9)
plt.tight_layout()
p3 = savefig('03_monthly_pickups.png')

# 4. Monthly revenue
monthly_rev = df_nz.groupby('pickup_month')['total_amount'].sum()
fig, ax = plt.subplots(figsize=(10,5))
monthly_rev.plot(kind='line', marker='o', color='darkblue', linewidth=2, ax=ax)
ax.set_title('Monthly Revenue Trend', fontsize=13, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Total Revenue ($)')
ax.set_xticks(range(1,13)); ax.set_xticklabels(month_labels)
ax.grid(True, alpha=0.3)
plt.tight_layout()
p4 = savefig('04_monthly_revenue.png')

# 5. Quarterly revenue pie
quarterly_rev = df_nz.groupby('quarter')['total_amount'].sum()
quarterly_pct = (quarterly_rev / quarterly_rev.sum() * 100).round(2)
fig, ax = plt.subplots(figsize=(7,7))
ax.pie(quarterly_pct, labels=['Q1','Q2','Q3','Q4'], autopct='%1.1f%%',
       colors=['#2196F3','#4CAF50','#FF9800','#F44336'], startangle=90, textprops={'fontsize':12})
ax.set_title('Revenue Share by Quarter', fontsize=13, fontweight='bold')
plt.tight_layout()
p5 = savefig('05_quarterly_revenue.png')

# 6. Distance vs Fare scatter
df_dist = df_nz[df_nz['trip_distance'] > 0]
fig, ax = plt.subplots(figsize=(10,5))
ax.scatter(df_dist['trip_distance'], df_dist['fare_amount'], alpha=0.05, s=3, color='steelblue')
ax.set_title('Trip Distance vs Fare Amount', fontsize=13, fontweight='bold')
ax.set_xlabel('Trip Distance (miles)'); ax.set_ylabel('Fare Amount ($)')
ax.set_xlim(0,50); ax.set_ylim(0,200)
corr_dist_fare = df_dist['trip_distance'].corr(df_dist['fare_amount'])
ax.text(35, 180, f'r = {corr_dist_fare:.4f}', fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat'))
plt.tight_layout()
p6 = savefig('06_distance_vs_fare.png')

# 7. Duration vs Fare
fig, ax = plt.subplots(figsize=(10,5))
ax.scatter(df_nz['trip_duration'], df_nz['fare_amount'], alpha=0.05, s=3, color='darkorange')
ax.set_title('Trip Duration vs Fare Amount', fontsize=13, fontweight='bold')
ax.set_xlabel('Trip Duration (min)'); ax.set_ylabel('Fare Amount ($)')
ax.set_xlim(0,120); ax.set_ylim(0,200)
corr_dur_fare = df_nz['trip_duration'].corr(df_nz['fare_amount'])
ax.text(85, 180, f'r = {corr_dur_fare:.4f}', fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat'))
plt.tight_layout()
p7 = savefig('07_duration_vs_fare.png')

# 8. Passenger vs Fare
avg_fare_pass = df_nz.groupby('passenger_count')['fare_amount'].mean()
fig, ax = plt.subplots(figsize=(8,5))
avg_fare_pass.plot(kind='bar', color='mediumpurple', edgecolor='black', ax=ax)
ax.set_title('Average Fare by Passenger Count', fontsize=13, fontweight='bold')
ax.set_xlabel('Passenger Count'); ax.set_ylabel('Avg Fare ($)')
ax.set_xticklabels(avg_fare_pass.index.astype(int), rotation=0)
plt.tight_layout()
p8 = savefig('08_passenger_vs_fare.png')

# 9. Tip vs Distance
df_tip = df_nz[(df_nz['tip_amount']>0) & (df_nz['trip_distance']>0)]
fig, ax = plt.subplots(figsize=(10,5))
ax.scatter(df_tip['trip_distance'], df_tip['tip_amount'], alpha=0.05, s=3, color='green')
ax.set_title('Trip Distance vs Tip Amount', fontsize=13, fontweight='bold')
ax.set_xlabel('Trip Distance (miles)'); ax.set_ylabel('Tip Amount ($)')
ax.set_xlim(0,40); ax.set_ylim(0,50)
corr_tip = df_tip['trip_distance'].corr(df_tip['tip_amount'])
ax.text(28, 45, f'r = {corr_tip:.4f}', fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat'))
plt.tight_layout()
p9 = savefig('09_distance_vs_tip.png')

# 10. Payment type
payment_labels = {1:'Credit Card',2:'Cash',3:'No Charge',4:'Dispute'}
payment_dist = df['payment_type'].map(payment_labels).value_counts()
fig, axes = plt.subplots(1,2,figsize=(12,5))
payment_dist.plot(kind='bar', color=['#2196F3','#4CAF50','#FF9800','#F44336'], edgecolor='black', ax=axes[0])
axes[0].set_title('Payment Type Distribution', fontsize=12, fontweight='bold')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30)
axes[1].pie(payment_dist, labels=payment_dist.index, autopct='%1.1f%%',
            colors=['#2196F3','#4CAF50','#FF9800','#F44336'], startangle=90)
axes[1].set_title('Payment Type Proportion', fontsize=12, fontweight='bold')
plt.tight_layout()
p10 = savefig('10_payment_types.png')

# 11. Choropleth map
fig, ax = plt.subplots(1,1,figsize=(10,10))
zones_with_trips.plot(column='trip_count', ax=ax, legend=True,
    legend_kwds={'label':'Number of Trips','orientation':'vertical'},
    cmap='YlOrRd', edgecolor='black', linewidth=0.3)
ax.set_title('NYC Taxi Zone-wise Trip Density (2023)', fontsize=13, fontweight='bold')
ax.set_axis_off()
plt.tight_layout()
p11 = savefig('11_choropleth_map.png')

# 12. Weekday vs Weekend hourly
weekday_h = df_merged[~df_merged['is_weekend']].groupby('pickup_hour').size()
weekend_h = df_merged[df_merged['is_weekend']].groupby('pickup_hour').size()
fig, ax = plt.subplots(figsize=(10,5))
ax.plot(weekday_h.index, weekday_h.values, marker='o', label='Weekdays', linewidth=2, color='steelblue')
ax.plot(weekend_h.index, weekend_h.values, marker='s', label='Weekends', linewidth=2, color='coral')
ax.set_title('Hourly Traffic: Weekdays vs Weekends', fontsize=13, fontweight='bold')
ax.set_xlabel('Hour'); ax.set_ylabel('Trips'); ax.set_xticks(range(24))
ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
plt.tight_layout()
p12 = savefig('12_weekday_vs_weekend.png')

# 13. Night vs Day revenue
night_hours = [23,0,1,2,3,4]
night_rev = df_merged[df_merged['pickup_hour'].isin(night_hours)]['total_amount'].sum()
day_rev = df_merged[~df_merged['pickup_hour'].isin(night_hours)]['total_amount'].sum()
fig, ax = plt.subplots(figsize=(6,6))
ax.pie([day_rev, night_rev], labels=['Daytime (6AM-10PM)','Nighttime (11PM-5AM)'],
       autopct='%1.1f%%', colors=['#FFD700','#191970'], startangle=90, textprops={'fontsize':11})
ax.set_title('Revenue: Daytime vs Nighttime', fontsize=13, fontweight='bold')
plt.tight_layout()
p13 = savefig('13_day_vs_night_revenue.png')

# 14. Fare per mile per passenger
df_fpm = df_merged[(df_merged['trip_distance']>0) & (df_merged['fare_amount']>0)].copy()
df_fpm['fare_per_mile'] = df_fpm['fare_amount'] / df_fpm['trip_distance']
df_fpm['fpmpp'] = df_fpm['fare_per_mile'] / df_fpm['passenger_count']
avg_fpmpp = df_fpm.groupby('passenger_count')['fpmpp'].mean()
fig, ax = plt.subplots(figsize=(8,5))
avg_fpmpp.plot(kind='bar', color='teal', edgecolor='black', ax=ax)
ax.set_title('Avg Fare/Mile/Passenger by Passenger Count', fontsize=13, fontweight='bold')
ax.set_xlabel('Passengers'); ax.set_ylabel('$/mile/passenger')
ax.set_xticklabels(avg_fpmpp.index.astype(int), rotation=0)
plt.tight_layout()
p14 = savefig('14_fare_per_mile_passenger.png')

# 15. Fare per mile by hour and day
fpm_hour = df_fpm.groupby('pickup_hour')['fare_per_mile'].mean()
fpm_day = df_fpm.groupby('pickup_day')['fare_per_mile'].mean().reindex(day_order)
fig, axes = plt.subplots(1,2,figsize=(14,5))
fpm_hour.plot(kind='line', marker='o', color='darkblue', linewidth=2, ax=axes[0])
axes[0].set_title('Avg Fare/Mile by Hour', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Hour'); axes[0].set_ylabel('$/mile'); axes[0].set_xticks(range(24))
axes[0].grid(True, alpha=0.3)
fpm_day.plot(kind='bar', color='darkorange', edgecolor='black', ax=axes[1])
axes[1].set_title('Avg Fare/Mile by Day', fontsize=12, fontweight='bold')
axes[1].set_xticklabels(day_order, rotation=30, fontsize=9)
plt.tight_layout()
p15 = savefig('15_fare_per_mile_hour_day.png')

# 16. Vendor fare comparison tiered
vendor_labels = {1:'CMT',2:'VeriFone'}
df_fpm['vendor'] = df_fpm['VendorID'].map(vendor_labels)
df_fpm['tier'] = df_fpm['trip_distance'].apply(assign_tier)
tier_vendor = df_fpm.groupby(['tier','vendor'])['fare_per_mile'].mean().unstack().reindex(tier_order)
fig, ax = plt.subplots(figsize=(10,5))
tier_vendor.plot(kind='bar', ax=ax, edgecolor='black', width=0.7)
ax.set_title('Avg Fare/Mile by Distance Tier & Vendor', fontsize=13, fontweight='bold')
ax.set_xlabel('Distance Tier'); ax.set_ylabel('$/mile')
ax.set_xticklabels(tier_order, rotation=0, fontsize=9); ax.legend(title='Vendor')
plt.tight_layout()
p16 = savefig('16_vendor_tiered_fare.png')

# 17. Tip % analysis
df_tip_a = df_merged[(df_merged['payment_type']==1) & (df_merged['fare_amount']>0)].copy()
df_tip_a['tip_pct'] = (df_tip_a['tip_amount']/df_tip_a['fare_amount'])*100
df_tip_a['tier'] = df_tip_a['trip_distance'].apply(assign_tier)
tip_dist = df_tip_a.groupby('tier')['tip_pct'].mean().reindex(tier_order)
tip_hour = df_tip_a.groupby('pickup_hour')['tip_pct'].mean()
tip_pass = df_tip_a.groupby('passenger_count')['tip_pct'].mean()
fig, axes = plt.subplots(1,3,figsize=(18,5))
tip_dist.plot(kind='bar', color='seagreen', edgecolor='black', ax=axes[0])
axes[0].set_title('Avg Tip % by Distance', fontsize=11, fontweight='bold')
axes[0].set_ylabel('Tip %'); axes[0].set_xticklabels(tier_order, rotation=15, fontsize=8)
tip_pass.plot(kind='bar', color='royalblue', edgecolor='black', ax=axes[1])
axes[1].set_title('Avg Tip % by Passengers', fontsize=11, fontweight='bold')
axes[1].set_xticklabels(tip_pass.index.astype(int), rotation=0)
tip_hour.plot(kind='line', marker='o', color='crimson', linewidth=2, ax=axes[2])
axes[2].set_title('Avg Tip % by Hour', fontsize=11, fontweight='bold')
axes[2].set_xticks(range(24)); axes[2].grid(True, alpha=0.3)
plt.tight_layout()
p17 = savefig('17_tip_analysis.png')

# 18. Passenger count by hour and day
avg_ph = df_merged.groupby('pickup_hour')['passenger_count'].mean()
avg_pd = df_merged.groupby('pickup_day')['passenger_count'].mean().reindex(day_order)
fig, axes = plt.subplots(1,2,figsize=(14,5))
avg_ph.plot(kind='line', marker='o', color='purple', linewidth=2, ax=axes[0])
axes[0].set_title('Avg Passenger Count by Hour', fontsize=12, fontweight='bold')
axes[0].set_xticks(range(24)); axes[0].grid(True, alpha=0.3)
avg_pd.plot(kind='bar', color='teal', edgecolor='black', ax=axes[1])
axes[1].set_title('Avg Passenger Count by Day', fontsize=12, fontweight='bold')
axes[1].set_xticklabels(day_order, rotation=30, fontsize=9)
plt.tight_layout()
p18 = savefig('18_passenger_trends.png')

# 19. Surcharge frequency
surcharge_cols_s = ['extra','mta_tax','improvement_surcharge','congestion_surcharge','airport_fee']
surcharge_freq = {c: (df_merged[c]>0).mean()*100 for c in surcharge_cols_s}
fig, ax = plt.subplots(figsize=(8,5))
pd.Series(surcharge_freq).plot(kind='barh', color='indianred', edgecolor='black', ax=ax)
ax.set_title('Surcharge Application Frequency (%)', fontsize=13, fontweight='bold')
ax.set_xlabel('% of Trips')
plt.tight_layout()
p19 = savefig('19_surcharge_frequency.png')

# 20. Top pickup/dropoff zones
top_pu = df_merged.groupby('PU_zone').size().sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(10,5))
top_pu.plot(kind='barh', color='steelblue', edgecolor='black', ax=ax)
ax.set_title('Top 10 Pickup Zones', fontsize=13, fontweight='bold')
ax.set_xlabel('Trips'); ax.invert_yaxis()
plt.tight_layout()
p20 = savefig('20_top_pickup_zones.png')

print("All plots generated.")

# ── Build PDF Report ───────────────────────────────────────────────────────
print("Building PDF report...")

class ReportPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font('Helvetica','I',8)
            self.cell(0, 8, 'EDA: Optimising NYC Taxi Operations', align='C')
            self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica','I',8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def section_title(self, title):
        self.set_font('Helvetica','B',14)
        self.set_fill_color(41,128,185)
        self.set_text_color(255,255,255)
        self.cell(0, 10, title, fill=True, new_x='LMARGIN', new_y='NEXT')
        self.set_text_color(0,0,0)
        self.ln(4)

    def sub_title(self, title):
        self.set_font('Helvetica','B',11)
        self.set_text_color(41,128,185)
        self.cell(0, 8, title, new_x='LMARGIN', new_y='NEXT')
        self.set_text_color(0,0,0)
        self.ln(2)

    def body_text(self, text):
        self.set_font('Helvetica','',9)
        self.multi_cell(0, 5, text)
        self.ln(2)

    def add_plot(self, path, w=180):
        if os.path.exists(path):
            if self.get_y() + 90 > 270:
                self.add_page()
            self.image(path, x=15, w=w)
            self.ln(5)

pdf = ReportPDF()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ── Title Page ──
pdf.add_page()
pdf.ln(40)
pdf.set_font('Helvetica','B',24)
pdf.cell(0, 15, 'EDA: Optimising NYC Taxi Operations', align='C', new_x='LMARGIN', new_y='NEXT')
pdf.ln(10)
pdf.set_font('Helvetica','',14)
pdf.cell(0, 10, 'New York City Yellow Taxi Trip Data Analysis (2023)', align='C', new_x='LMARGIN', new_y='NEXT')
pdf.ln(10)
pdf.set_font('Helvetica','',12)
pdf.cell(0, 10, 'Assignment ID: EDA/02', align='C', new_x='LMARGIN', new_y='NEXT')
pdf.ln(30)
pdf.set_font('Helvetica','I',10)
pdf.cell(0, 8, 'Prepared using Python (NumPy, Pandas, Matplotlib, Seaborn, GeoPandas)', align='C', new_x='LMARGIN', new_y='NEXT')

# ── 1. Problem Statement & Approach ──
pdf.add_page()
pdf.section_title('1. Problem Statement')
pdf.body_text(
    'As an analyst at an upcoming taxi operation in NYC, the objective is to use the 2023 yellow taxi trip data '
    'to uncover insights that help optimise taxi operations. The goal is to analyse patterns in the data that '
    'inform strategic decisions to improve service efficiency, maximise revenue, and enhance passenger experience.'
)

pdf.sub_title('1.1 Analysis Approach')
pdf.body_text(
    'The analysis follows a structured approach:\n'
    '1. Data Preparation: Loaded 12 monthly Parquet files, sampled 5% of trips stratified by date and hour, '
    'yielding ~1.82 million representative records.\n'
    '2. Data Cleaning: Fixed column inconsistencies, handled missing values via mode imputation, '
    'removed outliers (RatecodeID=99, unrealistic distances/fares, invalid payment types).\n'
    '3. General EDA: Temporal, financial, and geographical pattern analysis.\n'
    '4. Detailed EDA: Operational efficiency, pricing strategy, and customer experience analysis.\n'
    '5. Conclusions: Actionable recommendations for routing, positioning, and pricing.'
)

pdf.sub_title('1.2 Assumptions')
pdf.body_text(
    '- A 5% stratified sample (by date and hour) accurately represents the full dataset.\n'
    '- RatecodeID = 99 entries are system errors and were removed.\n'
    '- Negative monetary values are data entry errors; absolute values were used.\n'
    '- Trips with duration > 180 minutes or distance > 250 miles are outliers.\n'
    '- Cash tips are not recorded; tip analysis is limited to credit card payments.\n'
    '- Zero-distance trips within the same zone are valid (short intra-zone trips).'
)

# ── 2. Data Understanding ──
pdf.add_page()
pdf.section_title('2. Data Understanding')
pdf.body_text(
    'The dataset consists of 12 monthly Parquet files from the NYC Taxi and Limousine Commission (TLC) '
    'for the year 2023. Each file contains records of yellow taxi trips with 19 fields including:'
)
pdf.body_text(
    '- Temporal: tpep_pickup_datetime, tpep_dropoff_datetime\n'
    '- Spatial: PULocationID, DOLocationID (mapped to 263 taxi zones)\n'
    '- Trip: trip_distance, passenger_count, RatecodeID, VendorID\n'
    '- Financial: fare_amount, tip_amount, total_amount, extra, mta_tax, tolls_amount, '
    'improvement_surcharge, congestion_surcharge, airport_fee\n'
    '- Other: payment_type, store_and_fwd_flag'
)

pdf.sub_title('2.1 Variable Classification')
pdf.body_text(
    'Categorical Variables: VendorID, RatecodeID, PULocationID, DOLocationID, payment_type\n'
    'Numerical (Continuous): trip_distance, fare_amount, tip_amount, total_amount, extra, mta_tax, '
    'tolls_amount, improvement_surcharge, congestion_surcharge, airport_fee, trip_duration\n'
    'Numerical (Discrete): passenger_count\n'
    'Temporal: tpep_pickup_datetime, tpep_dropoff_datetime\n'
    'Ordinal: pickup_hour (derived)'
)

pdf.sub_title('2.2 Data Quality Issues Identified')
pdf.body_text(
    '1. Column naming inconsistency: "airport_fee" in January vs "Airport_fee" in Feb-Dec, '
    'causing two columns when files are concatenated.\n'
    '2. Missing values: ~3.4% null in passenger_count, RatecodeID, congestion_surcharge, airport_fee.\n'
    '3. Invalid RatecodeID = 99: ~10,472 records with undefined rate code (not in data dictionary).\n'
    '4. Negative monetary values: Small number of records with negative extra, mta_tax, '
    'improvement_surcharge, congestion_surcharge, airport_fee.\n'
    '5. Outliers: Trips with distance > 250 miles, fare > $1,000, payment_type = 0, '
    'zero-distance/high-fare combinations, dates outside 2023.'
)

# ── 3. Data Cleaning ──
pdf.add_page()
pdf.section_title('3. Data Cleaning and Manipulation')

pdf.sub_title('3.1 Fixing Columns')
pdf.body_text(
    '- Dropped store_and_fwd_flag (not useful for analysis).\n'
    '- Merged airport_fee/Airport_fee into a single column (handled during sampling by renaming).\n'
    '- Converted negative monetary values to absolute values.\n'
    '- Removed 10,472 rows with RatecodeID = 99 (undefined error code).'
)

pdf.sub_title('3.2 Handling Missing Values')
pdf.body_text(
    '- passenger_count (3.44% null): Imputed with mode (1.0). Also replaced 0 values with mode.\n'
    '- RatecodeID (3.44% null): Imputed with mode (1.0 = Standard rate).\n'
    '- congestion_surcharge (3.44% null): Imputed with mode (2.50).\n'
    '- airport_fee (3.44% null): Filled with 0 (most trips are non-airport).\n\n'
    'Approach rationale: Mode imputation preserves the dominant distribution pattern. '
    'For passenger_count, the mode (1) represents solo riders which is the most common scenario. '
    'For RatecodeID, Standard rate (1) applies to the vast majority of trips.'
)

pdf.sub_title('3.3 Handling Outliers')
pdf.body_text(
    '- Removed passenger_count > 6 (very few instances, likely errors).\n'
    '- Removed trips with distance < 0.1 miles and fare > $300 (meter errors).\n'
    '- Removed trips with zero distance and zero fare but different PU/DO zones.\n'
    '- Removed trips with distance > 250 miles (unrealistic for NYC).\n'
    '- Removed trips with fare > $1,000 (extreme outliers).\n'
    '- Removed payment_type = 0 (undefined in data dictionary).\n'
    '- Filtered to 2023 dates only.\n'
    '- Removed trips with duration <= 0 or > 180 minutes.\n\n'
    f'Final dataset: 1,818,581 rows after cleaning.'
)

pdf.sub_title('3.4 Derived Metrics')
pdf.body_text(
    'Created the following derived columns for analysis:\n'
    '- pickup_hour: Hour extracted from pickup datetime (temporal analysis)\n'
    '- pickup_day: Day of week from pickup datetime\n'
    '- pickup_month: Month from pickup datetime\n'
    '- trip_duration: Difference between dropoff and pickup times in minutes\n'
    '- fare_per_mile: fare_amount / trip_distance (pricing analysis)\n'
    '- tip_pct: (tip_amount / fare_amount) * 100 (tipping behavior analysis)\n'
    '- speed_mph: trip_distance / (trip_duration / 60) (route efficiency analysis)\n'
    '- distance_tier: Short (0-2 mi), Medium (2-5 mi), Long (5+ mi) (tiered pricing analysis)'
)

# ── 4. Exploratory Data Analysis ──
pdf.add_page()
pdf.section_title('4. Exploratory Data Analysis')

pdf.sub_title('4.1 Temporal Analysis')
pdf.body_text(
    'Analysed the distribution of taxi pickups across hours, days, and months to identify demand patterns.'
)
pdf.add_plot(p1)
pdf.body_text(
    f'Peak pickup hour: 6 PM (128,807 sampled trips). Quietest hour: 4 AM (9,191 trips). '
    'Demand builds from 6 AM, peaks during evening rush (5-7 PM), and drops sharply after midnight.'
)

pdf.add_page()
pdf.add_plot(p2)
pdf.body_text(
    f'Busiest day: Thursday (285,132 pickups). Quietest: Monday (226,916). '
    'Weekdays consistently outperform weekends, with Thursday and Friday leading.'
)

pdf.add_plot(p3)
pdf.body_text(
    f'Busiest month: May (167,854 pickups). Quietest: September (132,931). '
    'Spring and autumn months show higher activity; summer dips slightly (vacations).'
)

# Financial Analysis
pdf.add_page()
pdf.sub_title('4.2 Financial Analysis')

pdf.add_plot(p4)
pdf.body_text(
    'Monthly revenue follows pickup volume trends. May and October are the highest revenue months '
    '($4.9M each in sampled data). January and September show the lowest revenue.'
)

pdf.add_plot(p5)
pdf.body_text(
    f'Q2 and Q4 contribute the most to annual revenue (26.8% each), while Q3 contributes the least (22.7%). '
    'Q1 accounts for 23.7%.'
)

pdf.add_page()
pdf.add_plot(p6)
pdf.body_text(
    f'Strong positive correlation (r = {corr_dist_fare:.4f}) between trip distance and fare amount. '
    'The relationship is nearly linear, confirming the distance-based metering system.'
)

pdf.add_plot(p7)
pdf.body_text(
    f'Strong positive correlation (r = {corr_dur_fare:.4f}) between trip duration and fare. '
    'Fares are driven by both time and distance components of the meter.'
)

pdf.add_page()
pdf.add_plot(p8)
pdf.body_text(
    'Weak correlation (r = 0.0466) between passenger count and fare. Fares are distance/time-based, '
    'not passenger-based. Average fare is relatively consistent across passenger counts.'
)

pdf.add_plot(p9)
pdf.body_text(
    f'Moderate positive correlation (r = {corr_tip:.4f}) between trip distance and tip amount. '
    'Longer trips tend to receive higher absolute tips.'
)

# Payment types
pdf.add_page()
pdf.add_plot(p10)
pdf.body_text(
    'Credit card is the dominant payment method (81.4%), followed by cash (17.3%). '
    'Disputes (0.8%) and no-charge trips (0.5%) are minimal.'
)

# Geographical
pdf.sub_title('4.3 Geographical Analysis')
pdf.add_plot(p11)
pdf.body_text(
    'The choropleth map clearly shows Manhattan as the dominant hub for taxi activity. '
    'JFK Airport (96,592 trips), Upper East Side South (86,792), and Midtown Center (85,829) '
    'are the top three pickup zones. Airport zones show concentrated high-volume activity.'
)

pdf.add_page()
pdf.add_plot(p20)
pdf.body_text(
    'The top 10 pickup zones are predominantly in Manhattan (Midtown, Upper East/West Side, '
    'Penn Station) and the two major airports (JFK, LaGuardia).'
)

# ── 5. Detailed EDA ──
pdf.add_page()
pdf.section_title('5. Detailed EDA: Insights and Strategies')

pdf.sub_title('5.1 Operational Efficiency')
pdf.body_text(
    'Slow Routes Analysis: Routes within zone 100 (Borough Park) and between Midtown zones '
    'show the lowest average speeds (3.5-5.7 mph) during peak hours. During the noon hour, '
    'routes from zone 186 to 100 average only 3.5 mph. Rush hour (5 PM) sees zone 100 internal '
    'routes at 3.7 mph and Midtown East to Times Square at 4.0 mph.'
)

pdf.add_plot(p12)
pdf.body_text(
    'Key insight: Weekday traffic follows a bimodal pattern (morning rush 8-9 AM, evening rush 5-7 PM). '
    'Weekend traffic starts later and peaks in the afternoon/evening without a morning rush. '
    'This informs differential dispatching strategies for weekdays vs weekends.'
)

pdf.body_text(
    f'Top 5 busiest hours (estimated actual trips):\n'
    '  6 PM: ~2,576,200 trips | 5 PM: ~2,460,860 | 7 PM: ~2,312,600\n'
    '  4 PM: ~2,272,160 | 3 PM: ~2,271,260\n\n'
    'Pickup/Dropoff Ratio Analysis:\n'
    '  Highest ratio zones (more pickups than dropoffs): East Elmhurst (8.4x), JFK Airport (4.6x), '
    'LaGuardia Airport (2.9x). These are "source" zones where cabs pick up but rarely drop off.\n'
    '  Lowest ratio zones receive more dropoffs than pickups, indicating cabs become idle there.'
)

pdf.body_text(
    'Night Hours (11PM-5AM): Entertainment zones dominate night pickups. '
    f'Night revenue accounts for 11.4% of total ($5.98M sampled), while daytime contributes 88.6%.'
)
pdf.add_plot(p13)

# Pricing Strategy
pdf.add_page()
pdf.sub_title('5.2 Pricing Strategy')

pdf.add_plot(p14)
pdf.body_text(
    'Fare per mile per passenger decreases significantly with more passengers: '
    '1 passenger = $10.86/mi, 2 = $6.43/mi, 5 = $1.71/mi, 6 = $1.35/mi. '
    'This suggests group rides offer better value per person.'
)

pdf.add_plot(p15)
pdf.body_text(
    'Fare per mile is highest during late night/early morning hours (higher base rates + surcharges) '
    'and lowest during midday. Across days, rates are relatively consistent with slight weekend premiums.'
)

pdf.add_page()
pdf.add_plot(p16)
pdf.body_text(
    'Tiered vendor comparison reveals VeriFone charges significantly more per mile for short trips '
    '(0-2 miles: $17.90/mi vs CMT $9.79/mi). For medium and long trips, both vendors converge '
    '(~$6.4-6.6/mi for medium, ~$4.5/mi for long). The short-trip premium likely reflects '
    'minimum fare thresholds.'
)

# Customer Experience
pdf.sub_title('5.3 Customer Experience')
pdf.add_plot(p17)
pdf.body_text(
    f'Overall average tip percentage: 26.6% (credit card trips only).\n'
    '- By distance: Short trips receive slightly higher tip percentages than long trips.\n'
    '- By passengers: Tip % is relatively stable across passenger counts.\n'
    '- By hour: Tips are slightly higher during early morning and late evening hours.\n\n'
    'Low tip (<10%) vs High tip (>25%) comparison:\n'
    '  Low-tip trips: longer distance (4.53 mi), higher fare ($25.79), longer duration (19.8 min)\n'
    '  High-tip trips: shorter distance (2.29 mi), lower fare ($14.43), shorter duration (12.2 min)\n'
    'This suggests passengers tip a higher percentage on shorter, cheaper trips.'
)

pdf.add_page()
pdf.add_plot(p18)
pdf.body_text(
    'Average passenger count peaks during late night hours (midnight-3 AM) when group travel is more common. '
    'Weekends show slightly higher average passenger counts than weekdays. '
    'Zones like Ocean Parkway South (2.6 avg) and Rossville/Woodrow (2.3 avg) have the highest '
    'average passenger counts, while most Manhattan zones average around 1.3-1.4 passengers.'
)

pdf.add_plot(p19)
pdf.body_text(
    'Surcharge application rates:\n'
    '- improvement_surcharge: 100% (applied to all trips)\n'
    '- mta_tax: 99.1%\n'
    '- congestion_surcharge: 92.9%\n'
    '- extra charges: 62.3% (rush hour and overnight surcharges)\n'
    '- airport_fee: 8.8% (only at JFK and LaGuardia)\n\n'
    'Extra charges are most frequently applied during evening rush hours and overnight periods. '
    'Airport fees are concentrated at JFK (90,204 trips) and LaGuardia (63,045 trips).'
)

# ── 6. Conclusions ──
pdf.add_page()
pdf.section_title('6. Conclusions and Recommendations')

pdf.sub_title('6.1 Routing and Dispatching Optimization')
pdf.body_text(
    '1. Peak Hour Deployment: Deploy maximum fleet during 3-7 PM (the five busiest hours account for '
    '~12 million estimated annual trips). Focus on Manhattan business districts.\n\n'
    '2. Slow Route Avoidance: Routes within Borough Park (zone 100) and between Midtown zones '
    'consistently show speeds below 5 mph during peak hours. Navigation systems should flag these '
    'and suggest alternatives.\n\n'
    '3. Night Operations: Concentrate night-shift cabs in entertainment zones (East Village, '
    'West Village, Lower East Side) during 11 PM-2 AM, then shift to residential areas.\n\n'
    '4. Weekend Strategy: Delay morning deployment on weekends (demand starts later) and extend '
    'afternoon/evening coverage. No morning rush pattern on weekends.\n\n'
    '5. Airport Corridors: Maintain dedicated availability at JFK and LaGuardia. East Elmhurst '
    '(pickup/dropoff ratio of 8.4x) is a strong "source" zone needing return-trip planning.'
)

pdf.sub_title('6.2 Strategic Cab Positioning')
pdf.body_text(
    '1. High-Demand Zone Focus: Position majority of fleet in top zones - JFK Airport, '
    'Upper East Side South, Midtown Center, Upper East Side North, Midtown East. These five zones '
    'alone account for over 410,000 sampled trips.\n\n'
    '2. Pickup/Dropoff Imbalance: Zones with low pickup/dropoff ratios (more dropoffs) leave cabs idle. '
    'Proactively reposition cabs from these zones back to high-demand areas.\n\n'
    '3. Seasonal Adjustments: Scale up fleet in May and October (peak months) and reduce during '
    'September (lowest demand). Q2 and Q4 generate the most revenue.\n\n'
    '4. Borough Strategy: Manhattan dominates volume, but airport zones generate high-value, '
    'longer-distance trips. Maintain strategic presence at both.\n\n'
    '5. Night Positioning: During 11 PM-5 AM, reposition from business districts to nightlife zones. '
    'Night revenue is 11.4% of total despite fewer hours, indicating higher per-trip value.'
)

pdf.sub_title('6.3 Pricing Strategy')
pdf.body_text(
    '1. Dynamic Surge Pricing: Implement time-based adjustments - higher rates during peak hours '
    '(5-7 PM weekdays) when demand far exceeds supply, moderate rates during morning rush, '
    'lower rates during off-peak (10 AM-3 PM) to stimulate demand.\n\n'
    '2. Distance-Tiered Pricing: Short trips (0-2 mi) have the highest fare/mile ($9.79-17.90). '
    'Consider slight discounts on longer trips to incentivize them, as they generate higher '
    'total fares and are more fuel-efficient.\n\n'
    '3. Vendor Competitiveness: VeriFone charges significantly more for short trips. '
    'To compete, match or undercut short-trip pricing while maintaining parity on longer trips.\n\n'
    '4. Night Premium Balance: Night trips carry extra surcharges but represent only 11.4% of revenue. '
    'Moderate premiums that balance revenue with maintaining ridership.\n\n'
    '5. Digital Payment Incentives: Credit card payments (81.4% of trips) show higher tip rates. '
    'Encouraging digital payments through small discounts or loyalty points could increase driver '
    'earnings and overall service quality.\n\n'
    '6. Group Ride Value: Fare per mile per passenger drops sharply with more passengers. '
    'Promote shared rides during peak hours to serve more passengers with the same fleet.'
)

# Save
output_path = 'Report_NYC_Taxi_Operations.pdf'
pdf.output(output_path)
print(f"\nReport saved to: {output_path}")
print("Done!")
