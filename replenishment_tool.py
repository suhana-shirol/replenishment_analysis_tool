import streamlit as st
import pandas as pd
import numpy as np

# ----------------- Page config -----------------
st.set_page_config(page_title='Excess Inventory & Stockout Analyzer', layout='wide')

# ----------------- Session state -----------------
if 'excess_result' not in st.session_state:
    st.session_state['excess_result'] = None

if 'stockout_result' not in st.session_state:
    st.session_state['stockout_result'] = None


# ----------------- Helper functions -----------------
def read_generic_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(('.xlsx', '.xls')):
        return pd.read_excel(uploaded_file)
    else:
        return pd.read_csv(uploaded_file, low_memory=False)


def read_storage_file(uploaded_file):
    name = uploaded_file.name.lower()
    if not name.endswith(('.xlsx', '.xls')):
        return pd.read_csv(uploaded_file, low_memory=False)

    xls = pd.ExcelFile(uploaded_file)
    if 'Storage Type Codes' in xls.sheet_names:
        return pd.read_excel(xls, sheet_name='Storage Type Codes')
    else:
        return pd.read_excel(xls, sheet_name=0)


def compute_excess(consumption, rop, leadtime, lx03, storage, stockout):
    # --- Split LX03 into inventory and location ---
    inventory = lx03[['Material', 'Storage Type', 'Storage Bin', 'Available stock']].copy()
    location = lx03[['Storage Type', 'Material', 'Total Stock']].copy()

    # --- Consumption / demand prep ---
    consumption = consumption[['Material', 'Movement Type', 'Quantity', 'Order Type', 'Posting Date']].copy()
    rop = rop[['Material', 'ROP', 'Min', 'Max', 'Priority']].copy()
    leadtime = leadtime[['Part#', 'Supplier#', 'Del.Date', 'Created on', 'Unit Price', 'Cur']].copy()
    storage = storage.copy()
    stockout = stockout[['Material']].copy()

    consumption['Quantity'] = pd.to_numeric(consumption['Quantity'], errors='coerce')
    consumption['Posting Date'] = pd.to_datetime(consumption['Posting Date'], errors='coerce')

    gi = consumption[consumption['Movement Type'] > 200].copy()
    gi['Quantity'] = gi['Quantity'] * -1

    rop = rop[(rop['ROP'] > 0) & (rop['Max'] > 0)].copy()

    date_min = gi['Posting Date'].min()
    date_max = gi['Posting Date'].max()
    total_days = (date_max - date_min).days if pd.notna(date_min) and pd.notna(date_max) else 0

    demand_stats = (
        gi.groupby('Material', as_index=False)
          .agg(
              Quantity=('Quantity', 'sum'),
              Order_Type=('Order Type', lambda x: x.mode().iat[0] if not x.mode().empty else None)
          )
    )

    demand_stats['Avg Daily Demand'] = demand_stats['Quantity'] / (total_days + 1)
    demand_stats = demand_stats.merge(rop, on='Material', how='inner')
    demand_stats['OrderQty'] = demand_stats['Max'] - demand_stats['ROP']

    # --- Lead time / supplier stats ---
    leadtime['Del.Date'] = pd.to_datetime(leadtime['Del.Date'], errors='coerce')
    leadtime['Created on'] = pd.to_datetime(leadtime['Created on'], errors='coerce')
    leadtime['Days lead'] = (leadtime['Del.Date'] - leadtime['Created on']).dt.days
    leadtime = leadtime.dropna(subset=['Days lead'])

    exchange_rates = {
        'USD': 1.00,
        'EUR': 1.08,
        'GBP': 1.25,
        'CAD': 0.73,
        'MXN': 0.056,
        'JPY': 0.0066,
    }

    leadtime['rate'] = leadtime['Cur'].map(exchange_rates)
    leadtime['Unit Price'] = leadtime['Unit Price'] * leadtime['rate']

    supplier_stats = (
        leadtime
        .groupby(['Part#', 'Supplier#'], as_index=False)
        .agg(
            count=('Supplier#', 'size'),
            Days_lead=('Days lead', 'max'),
            UnitPrice_USD=('Unit Price', 'min')
        )
    )

    supplier_stats = supplier_stats.sort_values(
        ['Part#', 'count', 'Days_lead'],
        ascending=[True, False, False]
    )

    supplier_agg = supplier_stats.drop_duplicates(subset=['Part#'], keep='first')

    # --- Merge demand and supplier info ---
    merged = demand_stats.merge(
        supplier_agg,
        left_on='Material',
        right_on='Part#',
        how='left'
    )

    merged = merged.dropna(subset=['Days_lead'])

    merged['LTD'] = merged['Days_lead'] * merged['Avg Daily Demand']
    merged['Avg Inventory'] = merged['ROP'] - merged['LTD'] + (merged['OrderQty'] / 2)
    merged['Avg Inventory DoS'] = merged['Avg Inventory'] / merged['Avg Daily Demand']
    merged['1% Inventory'] = 0.01 * merged['Avg Inventory']
    merged['Savings (USD)'] = (merged['UnitPrice_USD'] * merged['1% Inventory']).round(2)

    # --- Current stock / storage sizing ---
    inventory['Available stock'] = pd.to_numeric(inventory['Available stock'], errors='coerce')

    current_stock = inventory.merge(
        storage,
        how='left',
        left_on='Storage Type',
        right_on='Storage Type Codes'
    )

    current_stock = current_stock.set_index('Material')

    shelf_cutoff = 20
    remstar_cutoff = 30

    index_counts = current_stock.index.value_counts()

    def mat_size(material):
        if material not in current_stock.index:
            return np.nan

        rows = current_stock.loc[material]

        if isinstance(rows, pd.Series):
            rows = rows.to_frame().T

        has_cabinet = (rows['Type'] == 'Cabinet').any()
        shelf_ge_cutoff = ((rows['Type'] == 'Shelf') & (rows['Available stock'] >= shelf_cutoff)).any()
        remstar_ge_cutoff = ((rows['Type'] == 'Remstar') & (rows['Available stock'] >= remstar_cutoff)).any()
        has_shelf_or_remstar = (rows['Type'].isin(['Shelf', 'Remstar'])).any()
        has_rack_or_bulk = (rows['Type'].isin(['Rack', 'Bulk'])).any()

        if has_cabinet or shelf_ge_cutoff or remstar_ge_cutoff:
            return 'S'

        if has_shelf_or_remstar:
            return 'M'

        if has_rack_or_bulk:
            return 'L'

        return np.nan

    merged['Size'] = merged['Material'].apply(mat_size)

    merged = merged[
        [
            'Material', 'Supplier#', 'Order_Type', 'Priority', 'Size',
            'Min', 'Max', 'ROP', 'OrderQty',
            'UnitPrice_USD', 'Avg Daily Demand', 'LTD',
            'Avg Inventory', 'Avg Inventory DoS', '1% Inventory', 'Savings (USD)'
        ]
    ].dropna()

    merged = merged.rename(columns={'UnitPrice_USD': 'Unit Price (USD)'})

    # --- Location / hall mapping ---
    location = location.dropna(subset=['Material'])

    location_agg = (
        location.sort_values(['Material', 'Total Stock'], ascending=[True, False])
        .drop_duplicates(subset='Material', keep='first')
    )

    hall_desc = {
        'NS5': 'Body', 'RE3': 'Body', 'NR5': 'Body',
        'NS3': 'Assembly', 'NP3': 'Assembly', 'RE5': 'Assembly', 'NR3': 'Assembly',
        'NS4': 'Body', 'RE1': 'Body', 'NR4': 'Body',
        'NS1': 'LC02', 'NP1': 'LC02', 'NR1': 'LC02',
        'NS2': 'WH01', 'NP2': 'WH01', 'NR2': 'WH01'
    }

    storage_type_desc = {
        'NS5': 'Cabinet', 'RE3': 'Remstar', 'NR5': 'Rack',
        'NS3': 'Cabinet', 'NP3': 'Shelf', 'RE5': 'Remstar', 'NR3': 'Rack',
        'NS4': 'Cabinet', 'RE1': 'Remstar', 'NR4': 'Rack',
        'NS1': 'Cabinet', 'NP1': 'Shelf', 'NR1': 'Rack',
        'NS2': 'Cabinet', 'NP2': 'Shelf', 'NR2': 'Rack'
    }

    location_merge = merged.merge(location_agg, on='Material', how='inner')

    stockout_materials = stockout['Material'].dropna().unique()
    location_merge = location_merge[~location_merge['Material'].isin(stockout_materials)]

    location_merge['Storage Hall'] = location_merge['Storage Type'].map(hall_desc)
    location_merge['Storage Container'] = location_merge['Storage Type'].map(storage_type_desc)

    location_merge['Linedown Flag'] = location_merge['Order_Type'] == 'OR09'
    location_merge['Supplier'] = pd.to_numeric(location_merge['Supplier#'], errors='coerce').astype('Int64')

    result = location_merge[
        [
            'Material', 'Supplier', 'Min', 'Max', 'ROP',
            'Avg Daily Demand', 'LTD', 'Avg Inventory', '1% Inventory', 'Savings (USD)',
            'Avg Inventory DoS', 'Unit Price (USD)', 'Linedown Flag',
            'Storage Hall', 'Storage Container', 'Priority', 'Size'
        ]
    ]

    return result


def compute_stockout(consumption, rop, stockout, leadtime, upper_date):
    # --- Parameters ---
    exchange_rates = {
        'USD': 1.00,
        'EUR': 1.08,
        'GBP': 1.25,
        'CAD': 0.73,
        'MXN': 0.056,
        'JPY': 0.0066,
    }

    # --- Consumption / demand prep ---
    consumption = consumption[['Material', 'Movement Type', 'Quantity', 'Order Type', 'Posting Date']].copy()
    rop = rop[['Material', 'ROP', 'Priority']].copy()
    stockout = stockout[
        [
            'Material', 'Supplier#', 'Priority', 'Min', 'Max',
            'Last Issue', 'Orders.Unit Price', 'Orders.Cur'
        ]
    ].copy()
    leadtime = leadtime[['Part#', 'Supplier#', 'Unit Price', 'Cur']].copy()

    consumption['Quantity'] = pd.to_numeric(consumption['Quantity'], errors='coerce')
    consumption['Posting Date'] = pd.to_datetime(consumption['Posting Date'], errors='coerce')

    gi = consumption[consumption['Movement Type'] > 200].copy()
    gi['Quantity'] = gi['Quantity'] * -1

    # --- Stockout data prep ---
    stockout = stockout.dropna(subset=['Last Issue']).copy()
    stockout['Last Issue'] = pd.to_datetime(stockout['Last Issue'], errors='coerce')

    merged = gi.merge(stockout, on='Material', how='inner')
    merged = merged[merged['Order Type'] == 'OR09'].copy()

    stocked_out_line_down_orders = merged[
        (merged['Posting Date'] >= merged['Last Issue']) &
        (merged['Posting Date'] <= upper_date)
    ].copy()

    # --- Attach ROP info and filter to very low ROPs ---
    so_ld_rop = stocked_out_line_down_orders.merge(rop, on='Material', how='left')
    so_ld_rop = so_ld_rop[so_ld_rop['ROP'] < 2].copy()

    so_ld_rop = so_ld_rop[
        [
            'Material', 'Supplier#', 'Posting Date', 'Quantity',
            'Priority_x', 'Priority_y', 'Min', 'Max',
            'ROP', 'Last Issue', 'Orders.Unit Price', 'Orders.Cur'
        ]
    ].copy()

    # --- Fill missing prices / currencies from leadtime ---
    filled_price = so_ld_rop.merge(
        leadtime,
        left_on=['Material', 'Supplier#'],
        right_on=['Part#', 'Supplier#'],
        how='left'
    ).drop_duplicates()

    filled_price['Orders.Unit Price'] = filled_price['Orders.Unit Price'].fillna(filled_price['Unit Price'])
    filled_price['Orders.Cur'] = filled_price['Orders.Cur'].fillna(filled_price['Cur'])

    filled_price['Priority'] = filled_price['Priority_x'].fillna(filled_price['Priority_y'])

    # --- Aggregate to material / supplier level ---
    result = (
        filled_price
        .groupby(
            [
                'Material', 'Supplier#', 'Priority', 'Min', 'Max', 'ROP',
                'Last Issue', 'Orders.Unit Price', 'Orders.Cur'
            ],
            dropna=False
        )
        .agg(Quantity=('Quantity', 'sum'))
        .reset_index()
    )

    result = result.sort_values('ROP', ascending=True).reset_index(drop=True)

    # --- Currency conversion to USD ---
    result['rate'] = result['Orders.Cur'].map(exchange_rates)
    result['Unit Price (USD)'] = result['Orders.Unit Price'] * result['rate']

    # --- Cleanup ---
    result['Supplier'] = pd.to_numeric(result['Supplier#'], errors='coerce').astype('Int64')
    result = result.rename(columns={'Quantity': 'Qty Requested when Stocked Out'})

    result = result[
        [
            'Material', 'Supplier', 'Priority', 'Min', 'Max', 'ROP',
            'Unit Price (USD)', 'Last Issue', 'Qty Requested when Stocked Out'
        ]
    ]

    return result


# ----------------- UI -----------------
st.title('Excess Inventory & Stockout Analyzer')

st.markdown(
    'Upload the required files once, then use the tabs below to run either **Excess Inventory** '
    'or **Stockout (Line down, ROP < 2)** analysis.'
)

with st.expander('Upload input files'):
    col1, col2, col3 = st.columns(3)
    with col1:
        consumption_file = st.file_uploader(
            'Consumption to order',
            type=['xlsx', 'xls', 'csv'],
            key='consumption'
        )
        rop_file = st.file_uploader(
            'MC46 Strategy proposal',
            type=['xlsx', 'xls', 'csv'],
            key='rop'
        )
    with col2:
        leadtime_file = st.file_uploader(
            'MRP Release Report',
            type=['xlsx', 'xls', 'csv'],
            key='leadtime'
        )
        lx03_file = st.file_uploader(
            'LX03',
            type=['xlsx', 'xls', 'csv'],
            key='lx03'
        )
    with col3:
        storage_file = st.file_uploader(
            'DataFrame Inputs (provided)',
            type=['xlsx', 'xls', 'csv'],
            key='storage'
        )
        stockout_file = st.file_uploader(
            'Stockout Report',
            type=['xlsx', 'xls', 'csv'],
            key='stockout'
        )

# ----------------- Tabs for the two workflows -----------------
tab_excess, tab_stockout = st.tabs(['Excess Inventory', 'Stockout Analysis'])

# ===== Excess Inventory Tab =====
with tab_excess:
    st.subheader('Excess Inventory Analysis')

    st.caption(
        '1. Click **Run Excess Inventory Analysis**.\n'
        '2. Use the **Minimum DoS** and **sorting options** to explore results.\n'
        '3. Download the filtered table as CSV if needed.'
    )

    run_analysis = st.button('Run Excess Inventory Analysis', key='run_excess')

    if run_analysis:
        required_files = [
            consumption_file, rop_file, leadtime_file,
            lx03_file, storage_file, stockout_file
        ]
        if not all(required_files):
            st.error('Please upload all required files before running the excess analysis.')
            st.session_state['excess_result'] = None
        else:
            try:
                consumption_df = read_generic_file(consumption_file)
                rop_df = read_generic_file(rop_file)
                leadtime_df = read_generic_file(leadtime_file)
                lx03_df = read_generic_file(lx03_file)
                storage_df = read_storage_file(storage_file)
                stockout_df = read_generic_file(stockout_file)

                result_df = compute_excess(
                    consumption_df,
                    rop_df,
                    leadtime_df,
                    lx03_df,
                    storage_df,
                    stockout_df
                )

                if result_df.empty:
                    st.warning('No excess inventory records found with the current logic.')
                    st.session_state['excess_result'] = None
                else:
                    st.success('Excess inventory analysis complete.')
                    st.session_state['excess_result'] = result_df

            except Exception as e:
                st.error(f'Error processing excess inventory analysis: {e}')
                st.session_state['excess_result'] = None

    # ----- Filter / sort using cached excess result -----
    result_df = st.session_state.get('excess_result')

    if result_df is not None:
        st.markdown('---')
        st.markdown('### Filter and sort')

        dos_series = result_df['Avg Inventory DoS'].dropna()

        if not dos_series.empty:
            dos_min = int(dos_series.min())
            dos_max = int(dos_series.max())

            min_dos = st.number_input(
                'Minimum Avg Inventory DoS',
                min_value=dos_min,
                max_value=dos_max,
                value=dos_min,
                step=1,
                format='%d'
            )

            filtered_df = result_df[result_df['Avg Inventory DoS'] >= min_dos].copy()
        else:
            filtered_df = result_df.copy()

        # ---- Custom Priority order: H, M, L, blanks ----
        priority_order = ['H', 'M', 'L', '']

        if 'Priority' in filtered_df.columns:
            filtered_df['Priority'] = (
                filtered_df['Priority']
                .fillna('')
                .replace(['nan', ' ', '  '], '')
            )
            filtered_df['Priority'] = pd.Categorical(
                filtered_df['Priority'],
                categories=priority_order,
                ordered=True
            )

        sort_options = ['Size', 'Priority', 'Linedown Flag', 'Unit Price (USD)', 'Storage Hall', 'Storage Container']
        sort_by = st.selectbox('Sort excess table by', sort_options, index=0, key='excess_sort_by')
        sort_ascending = st.checkbox('Sort ascending?', value=True, key='excess_sort_asc')

        filtered_df = filtered_df.sort_values(by=sort_by, ascending=sort_ascending)

        st.markdown('### Excess inventory results')
        st.dataframe(filtered_df, use_container_width=True)

        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label='Download excess inventory results as CSV',
            data=csv_data,
            file_name='excess_inventory_filtered.csv',
            mime='text/csv',
            key='excess_download'
        )
    else:
        st.info('Upload files and click **Run Excess Inventory Analysis** in this tab to see excess results.')

# ===== Stockout Analysis Tab =====
with tab_stockout:
    st.subheader('Stockout Analysis')

    st.caption(
        '1. Choose an **upper date** (when stockout report was pulled).\n'
        '2. Click **Run Stockout Analysis**.\n'
        '3. Sort results by **Priority** or **Unit Price (USD)** and download if needed.'
    )

    upper_date_input = st.date_input('Upper date for stockout analysis', key='upper_date')
    run_stockout = st.button('Run Stockout Analysis', key='run_stockout')

    if run_stockout:
        required_files_stockout = [
            consumption_file, rop_file, stockout_file, leadtime_file
        ]
        if not all(required_files_stockout):
            st.error('Please upload Consumption, ROP, Stockout, and Leadtime files to run the stockout analysis.')
            st.session_state['stockout_result'] = None
        else:
            try:
                consumption_df = read_generic_file(consumption_file)
                rop_df = read_generic_file(rop_file)
                stockout_df = read_generic_file(stockout_file)
                leadtime_df = read_generic_file(leadtime_file)

                upper_date = pd.to_datetime(upper_date_input)

                stockout_result = compute_stockout(
                    consumption_df,
                    rop_df,
                    stockout_df,
                    leadtime_df,
                    upper_date=upper_date
                )

                if stockout_result.empty:
                    st.warning('No qualifying stockout records found with the current logic.')
                    st.session_state['stockout_result'] = None
                else:
                    st.success('Stockout analysis complete.')
                    st.session_state['stockout_result'] = stockout_result

            except Exception as e:
                st.error(f'Error processing stockout analysis: {e}')
                st.session_state['stockout_result'] = None

    stockout_df = st.session_state.get('stockout_result')

    if stockout_df is not None:
        st.markdown('---')
        st.markdown('### Stockout results (Linedown, ROP < 2)')

        priority_order = ['H', 'M', 'L', '']
        if 'Priority' in stockout_df.columns:
            stockout_df['Priority'] = (
                stockout_df['Priority']
                .fillna('')
                .replace(['nan', ' ', '  '], '')
            )
            stockout_df['Priority'] = pd.Categorical(
                stockout_df['Priority'],
                categories=priority_order,
                ordered=True
            )

        sort_options_stockout = ['Priority', 'Unit Price (USD)']
        sort_by_stockout = st.selectbox(
            'Sort stockout table by',
            sort_options_stockout,
            index=0,
            key='stockout_sort_by'
        )
        sort_ascending_stockout = st.checkbox(
            'Sort ascending?',
            value=True,
            key='stockout_sort_asc'
        )

        stockout_df_sorted = stockout_df.sort_values(
            by=sort_by_stockout,
            ascending=sort_ascending_stockout
        )

        if 'Last Issue' in stockout_df_sorted.columns:
            stockout_df_sorted['Last Issue'] = pd.to_datetime(
                stockout_df_sorted['Last Issue']
            ).dt.strftime('%Y-%m-%d')

        st.dataframe(stockout_df_sorted, use_container_width=True)

        stockout_csv = stockout_df_sorted.to_csv(index=False).encode('utf-8')
        st.download_button(
            label='Download stockout results as CSV',
            data=stockout_csv,
            file_name='stockout_analysis.csv',
            mime='text/csv',
            key='stockout_download'
        )
    else:
        st.info('Choose an upper date and click **Run Stockout Analysis** in this tab to see stockout results.')
