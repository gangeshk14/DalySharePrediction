"""
01_data_cleaning.py
Cleans and merges 4 raw datasets into a unified analysis-ready CSV.
Datasets: WHO GHE DALY, IHME SDI, World Bank WDI, World Bank CCKP Climate
"""

import pandas as pd
import numpy as np
import openpyxl
import warnings
import os
warnings.filterwarnings('ignore')

# ─── CONFIGURATION ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW = BASE_DIR+"/data/raw/"
OUT = BASE_DIR+"/data/"

COUNTRIES_14 = [
    'Bangladesh', 'Brunei Darussalam', 'Cambodia', 'China', 'India',
    'Indonesia', 'Japan', "Lao People's Democratic Republic", 'Malaysia',
    'Myanmar', 'Philippines', 'Republic of Korea', 'Singapore', 'Viet Nam'
]
ISO3 = ['BGD','BRN','KHM','CHN','IND','IDN','JPN','LAO','MYS','MMR','PHL','KOR','SGP','VNM']
COUNTRY_TO_ISO = dict(zip(COUNTRIES_14, ISO3))

# Standard name mapping across datasets
NAME_MAP = {
    'Korea, Rep.': 'Republic of Korea',
    'Lao PDR': "Lao People's Democratic Republic",
    'Vietnam': 'Viet Nam',
}

DALY_YEARS = [2000, 2010, 2015, 2019, 2020, 2021]

# ─── 1. WHO GHE DALY DATA ────────────────────────────────────────────────────
print("=" * 60)
print("1. Processing WHO GHE DALY data...")

wb = openpyxl.load_workbook(RAW + 'ghe2021daly_categorised_formattedcopy.xlsx', read_only=True)

# --- 1a. Total DALY rates from 'formatted' sheet (multi-year) ---
ws_fmt = wb['formatted']
fmt_rows = list(ws_fmt.iter_rows(values_only=True))
country_names_fmt = [str(fmt_rows[0][c]).strip() for c in range(1, 15)]

daly_total_records = []
# Pairs: (pop_row, daly_row, year) in the formatted sheet
year_pairs = [(1,2,2021), (3,4,2020), (5,6,2019), (7,8,2015), (9,10,2010), (11,12,2000)]

for pop_r, daly_r, year in year_pairs:
    for ci, cn in enumerate(country_names_fmt):
        col = ci + 1
        pop = float(fmt_rows[pop_r][col])
        daly = float(fmt_rows[daly_r][col])
        rate = (daly / pop) * 1000  # DALYs per 1000 population
        daly_total_records.append({
            'country': cn, 'year': year,
            'population_thousands': pop,
            'total_daly_thousands': daly,
            'daly_rate_per_1000': rate
        })

df_daly_total = pd.DataFrame(daly_total_records)
print(f"   Total DALY rates: {len(df_daly_total)} rows ({len(DALY_YEARS)} years × {len(country_names_fmt)} countries)")

# --- 1b. Disease category breakdown from 'categorised' sheet (2021 only) ---
ws_cat = wb['All ages Persons Categorised']
cat_rows = list(ws_cat.iter_rows(values_only=True))
countries_col = list(range(7, 21))
country_names_cat = [cat_rows[6][c] for c in countries_col]

# Category definitions (0-indexed rows, avoiding calculation duplicates)
CATEGORY_ROWS = {
    'infectious':  [14,15,16,17,18,19,21,22,23,24,25,26,27],
    'mpnc':        [30,31,32,33,34,35,36,37,38,39,40],
    'ncds':        [43,44,46,47,48,49,52],  # CVD excl Stroke + Stroke + Neoplasms combined
    'injuries':    [55,56,57],
    'mental':      [60,61,62,63,64,65],
    'substance':   [68,69],
    'others':      [72,73,74,75,76,77,78,79,80,81,82]
}

cat_records = []
for ci, cn in enumerate(country_names_cat):
    all_causes = float(cat_rows[10][countries_col[ci]])
    pop = float(cat_rows[9][countries_col[ci]])
    rec = {'country': cn, 'year': 2021, 'all_causes_thousands': all_causes}
    for cat_name, rows in CATEGORY_ROWS.items():
        cat_sum = 0.0
        for r in rows:
            v = cat_rows[r][countries_col[ci]]
            if v is not None:
                try: cat_sum += float(v)
                except: pass
        rec[f'daly_{cat_name}_thousands'] = cat_sum
        rec[f'share_{cat_name}'] = cat_sum / all_causes if all_causes > 0 else 0
    cat_records.append(rec)

df_daly_cat = pd.DataFrame(cat_records)
print(f"   Disease categories (2021): {len(df_daly_cat)} rows × {len(CATEGORY_ROWS)} categories")

# ─── 2. IHME SDI DATA ────────────────────────────────────────────────────────
print("\n2. Processing IHME SDI data...")

df_sdi_raw = pd.read_csv(RAW + 'IHME_GBD_2023_SDI_1950_2023_Y2025M10D12.csv')

# Exact name matching for our 14 countries
sdi_name_map = {
    'Bangladesh': 'Bangladesh',
    'Brunei Darussalam': 'Brunei Darussalam',
    'Cambodia': 'Cambodia',
    'China': 'China',
    'India': 'India',
    'Indonesia': 'Indonesia',
    'Japan': 'Japan',
    "Lao People's Democratic Republic": "Lao People's Democratic Republic",
    'Malaysia': 'Malaysia',
    'Myanmar': 'Myanmar',
    'Philippines': 'Philippines',
    'Republic of Korea': 'Republic of Korea',
    'Singapore': 'Singapore',
    'Viet Nam': 'Viet Nam',
}

df_sdi = df_sdi_raw[
    df_sdi_raw['location_name'].isin(sdi_name_map.keys()) &
    (df_sdi_raw['year_id'] >= 2000) &
    (df_sdi_raw['year_id'] <= 2021)
][['location_name', 'year_id', 'mean_value']].rename(columns={
    'location_name': 'country', 'year_id': 'year', 'mean_value': 'sdi'
})
print(f"   SDI: {len(df_sdi)} rows (14 countries × 22 years)")

# ─── 3. WORLD BANK WDI DATA ──────────────────────────────────────────────────
print("\n3. Processing World Bank WDI data...")

df_wdi_raw = pd.read_csv(RAW + 'wdi_data.csv')

# Clean: remove footer rows
df_wdi_raw = df_wdi_raw.dropna(subset=['Country Code'])
df_wdi_raw = df_wdi_raw[~df_wdi_raw['Country Name'].str.contains('Data from|Last Updated', na=False)]

# Standardize country names
df_wdi_raw['country'] = df_wdi_raw['Country Name'].replace(NAME_MAP)

# Pivot from wide to long
year_cols = [c for c in df_wdi_raw.columns if '[YR' in c]
year_map = {c: int(c.split('[')[0].strip()) for c in year_cols}

records = []
for _, row in df_wdi_raw.iterrows():
    for col, yr in year_map.items():
        val = row[col]
        if val == '..' or pd.isna(val):
            val = np.nan
        else:
            val = float(val)
        records.append({
            'country': row['country'],
            'year': yr,
            'indicator_code': row['Series Code'],
            'value': val
        })

df_wdi_long = pd.DataFrame(records)

# Pivot indicators to columns
INDICATOR_SHORT = {
    'NY.GDP.PCAP.PP.CD': 'gdp_per_capita_ppp',
    'SH.XPD.CHEX.GD.ZS': 'health_exp_pct_gdp',
    'SH.XPD.CHEX.PC.CD': 'health_exp_per_capita',
    'SH.MED.PHYS.ZS': 'physicians_per_1000',
    'SH.MED.BEDS.ZS': 'hospital_beds_per_1000',
    'SP.URB.TOTL.IN.ZS': 'urban_pop_pct',
    'SP.DYN.LE00.IN': 'life_expectancy',
    'SP.POP.65UP.TO.ZS': 'pop_65plus_pct',
    'EN.ATM.PM25.MC.M3': 'pm25_exposure',
    'EG.CFT.ACCS.ZS': 'clean_fuel_access_pct',
    'SE.ADT.LITR.ZS': 'literacy_rate',
    'SP.DYN.TFRT.IN': 'fertility_rate',
}

df_wdi_long['indicator'] = df_wdi_long['indicator_code'].map(INDICATOR_SHORT)
df_wdi_long = df_wdi_long.dropna(subset=['indicator'])

df_wdi = df_wdi_long.pivot_table(
    index=['country', 'year'], columns='indicator', values='value'
).reset_index()
df_wdi.columns.name = None

# Interpolate missing values per country
for country in df_wdi['country'].unique():
    mask = df_wdi['country'] == country
    for col in INDICATOR_SHORT.values():
        if col in df_wdi.columns:
            df_wdi.loc[mask, col] = df_wdi.loc[mask, col].interpolate(method='linear', limit_direction='both')

# Drop literacy_rate (71% missing, unreliable after interpolation)
if 'literacy_rate' in df_wdi.columns:
    df_wdi = df_wdi.drop(columns=['literacy_rate'])

print(f"   WDI: {len(df_wdi)} rows, {len([c for c in df_wdi.columns if c not in ['country','year']])} indicators")

# ─── 4. CLIMATE DATA (CCKP) ──────────────────────────────────────────────────
print("\n4. Processing CCKP climate data...")

climate_vars = {}
for sheet, var_name in [('tas', 'mean_temp'), ('tasmax', 'max_temp'), ('pr', 'precipitation')]:
    df_clim = pd.read_excel(RAW + 'climate_data.xlsx', sheet_name=sheet)
    # Filter to our 14 countries
    df_clim = df_clim[df_clim['code'].isin(ISO3)]
    # Melt to long format
    year_cols_clim = [c for c in df_clim.columns if c not in ['code', 'name']]
    df_melted = df_clim.melt(id_vars=['code', 'name'], value_vars=year_cols_clim,
                              var_name='year_raw', value_name=var_name)
    df_melted['year'] = df_melted['year_raw'].str.split('-').str[0].astype(int)
    df_melted = df_melted[(df_melted['year'] >= 2000) & (df_melted['year'] <= 2021)]
    climate_vars[var_name] = df_melted[['code', 'year', var_name]]

# Merge climate variables
df_climate = climate_vars['mean_temp']
for var in ['max_temp', 'precipitation']:
    df_climate = df_climate.merge(climate_vars[var], on=['code', 'year'], how='outer')

# Map ISO3 to country names
iso_to_country = {v: k for k, v in COUNTRY_TO_ISO.items()}
df_climate['country'] = df_climate['code'].map(iso_to_country)
df_climate = df_climate.drop(columns=['code'])

# Compute derived climate features
for country in df_climate['country'].unique():
    mask = df_climate['country'] == country
    # Temperature anomaly (deviation from country's 2000-2021 mean)
    mean_temp_baseline = df_climate.loc[mask, 'mean_temp'].mean()
    df_climate.loc[mask, 'temp_anomaly'] = df_climate.loc[mask, 'mean_temp'] - mean_temp_baseline
    # Year-over-year temperature change
    df_climate.loc[mask, 'temp_yoy_change'] = df_climate.loc[mask, 'mean_temp'].diff()

print(f"   Climate: {len(df_climate)} rows, {len([c for c in df_climate.columns if c not in ['country','year']])} features")

# ─── 5. MERGE ALL DATASETS ───────────────────────────────────────────────────
print("\n5. Merging all datasets...")

# Start with SDI (most complete: 14 countries × 22 years)
df_merged = df_sdi.copy()

# Add WDI features
df_merged = df_merged.merge(df_wdi, on=['country', 'year'], how='left')

# Add climate features
df_merged = df_merged.merge(df_climate, on=['country', 'year'], how='left')

# Add total DALY rates (only for DALY years)
df_merged = df_merged.merge(df_daly_total, on=['country', 'year'], how='left')

# Add disease category shares (2021 only)
cat_cols = [c for c in df_daly_cat.columns if c.startswith('share_') or c.startswith('daly_')]
df_merged = df_merged.merge(
    df_daly_cat[['country'] + cat_cols], on='country', how='left'
)

# Add ISO3 code
df_merged['iso3'] = df_merged['country'].map(COUNTRY_TO_ISO)

# Save
df_merged.to_csv(OUT + 'merged_full.csv', index=False)

# Also save DALY-years-only version (for modeling)
df_model = df_merged[df_merged['year'].isin(DALY_YEARS)].copy()
df_model.to_csv(OUT + 'merged_daly_years.csv', index=False)

print(f"   Full merged: {df_merged.shape}")
print(f"   DALY-years merged: {df_model.shape}")

# ─── 6. SUMMARY STATISTICS ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("DATA CLEANING SUMMARY")
print("=" * 60)
print(f"Countries: {len(df_merged['country'].unique())}")
print(f"Year range: {df_merged['year'].min()} - {df_merged['year'].max()}")
print(f"Total rows (full): {len(df_merged)}")
print(f"Total rows (DALY years): {len(df_model)}")
print(f"Features: {len(df_merged.columns)}")
print(f"\nMissing data in DALY-years subset:")
missing = df_model.isnull().sum()
missing = missing[missing > 0]
for col, count in missing.items():
    print(f"   {col}: {count}/{len(df_model)} ({count/len(df_model)*100:.0f}%)")

print("\nSDI range by country (2021):")
for _, row in df_model[df_model['year']==2021][['country','sdi']].sort_values('sdi').iterrows():
    print(f"   {row['country']:<40} SDI={row['sdi']:.3f}")

print(f"\n✓ Saved: {OUT}merged_full.csv")
print(f"✓ Saved: {OUT}merged_daly_years.csv")
