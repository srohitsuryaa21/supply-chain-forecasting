import pandas as pd
import numpy as np
import os
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC  = os.path.join(BASE, 'data', 'processed')

# ── Dash imports ──────────────────────────────────────────────────────────────
from dash import Dash, dcc, html, Input, Output, dash_table
import plotly.express as px
import plotly.graph_objects as go

# ── Load processed data ───────────────────────────────────────────────────────
master       = pd.read_csv(os.path.join(PROC, 'master_df.csv'),
                           parse_dates=['order_purchase_timestamp',
                                        'order_delivered_customer_date',
                                        'order_estimated_delivery_date'])
weekly       = pd.read_csv(os.path.join(PROC, 'weekly_demand.csv'),
                           parse_dates=['week_start'],
                           index_col='week_start')
inventory    = pd.read_csv(os.path.join(PROC, 'inventory_parameters.csv'))
seller_risk  = pd.read_csv(os.path.join(PROC, 'seller_risk_scores.csv'))

# ── Derived columns ───────────────────────────────────────────────────────────
master['revenue']     = master['price'] + master['freight_value']
master['late_delivery'] = (
    master['order_delivered_customer_date'] >
    master['order_estimated_delivery_date']
).astype(float)
master['year_month']  = pd.to_datetime(
    master['order_purchase_timestamp']).dt.to_period('M').astype(str)

# ── KPI calculations ──────────────────────────────────────────────────────────
total_revenue    = master['revenue'].sum()
total_orders     = master['order_id'].nunique()
avg_delivery     = (master['order_delivered_customer_date'] -
                    master['order_purchase_timestamp']).dt.days.mean()
late_rate        = master['late_delivery'].mean() * 100
top_categories   = (master.groupby('category')['revenue']
                    .sum().sort_values(ascending=False)
                    .head(10).reset_index())

# ── SARIMA forecast (rebuild from weekly for display) ────────────────────────
weekly_orders = weekly['orders'].dropna()
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    model = SARIMAX(weekly_orders,
                    order=(0, 1, 2),
                    seasonal_order=(1, 1, 1, 26),
                    enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False)
    forecast_steps = 12
    forecast       = model.forecast(steps=forecast_steps)
    conf_int       = model.get_forecast(steps=forecast_steps).conf_int()
    has_forecast   = True
except Exception as e:
    print(f"Forecast skipped: {e}")
    has_forecast   = False

# ── Colour palette ────────────────────────────────────────────────────────────
C = {
    'primary' : '#2C3E50',
    'accent'  : '#2980B9',
    'success' : '#27AE60',
    'warning' : '#E67E22',
    'danger'  : '#E74C3C',
    'muted'   : '#95A5A6',
    'bg'      : '#F8F9FA',
    'card'    : '#FFFFFF',
}

# ─────────────────────────────────────────────────────────────────────────────
# Layout helpers
# ─────────────────────────────────────────────────────────────────────────────
def kpi_card(title, value, color=C['accent'], subtitle=''):
    return html.Div([
        html.P(title, style={'fontSize':'12px','color':'#666',
                             'margin':'0 0 4px'}),
        html.H3(value, style={'fontSize':'24px','fontWeight':'600',
                              'color':color,'margin':'0'}),
        html.P(subtitle, style={'fontSize':'11px','color':'#999','margin':'4px 0 0'}),
    ], style={
        'background' : C['card'],
        'borderRadius': '10px',
        'padding'    : '16px 20px',
        'boxShadow'  : '0 1px 4px rgba(0,0,0,0.08)',
        'flex'       : '1',
        'minWidth'   : '160px',
    })

# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
app = Dash(__name__, title='Supply Chain Dashboard')

app.layout = html.Div(style={'backgroundColor': C['bg'],
                              'fontFamily': 'Segoe UI, sans-serif',
                              'minHeight': '100vh', 'padding': '24px'}, children=[

    # ── Header ────────────────────────────────────────────────────────────────
    html.Div([
        html.H1('Supply Chain Analytics Dashboard',
                style={'color': C['primary'], 'margin': '0',
                       'fontSize': '26px', 'fontWeight': '600'}),
        html.P('Olist Brazilian E-Commerce · Rohit Suryaa Saravanan · MSc Data Science, Hochschule Fulda',
               style={'color': '#888', 'margin': '4px 0 0', 'fontSize': '13px'}),
    ], style={'marginBottom': '24px'}),

    # ── KPI Row ───────────────────────────────────────────────────────────────
    html.Div([
        kpi_card('Total Revenue',    f"R${total_revenue/1e6:.2f}M",
                 C['accent'],  'All time'),
        kpi_card('Total Orders',     f"{total_orders:,}",
                 C['primary'], 'Unique orders'),
        kpi_card('Avg Delivery',     f"{avg_delivery:.1f} days",
                 C['success'], 'Order to door'),
        kpi_card('Late Rate',        f"{late_rate:.1f}%",
                 C['danger'] if late_rate > 10 else C['success'],
                 'Of all deliveries'),
        kpi_card('Sellers Scored',   f"{len(seller_risk):,}",
                 C['warning'], 'Risk assessed'),
    ], style={'display':'flex','gap':'16px','flexWrap':'wrap','marginBottom':'24px'}),

    # ── Row 1: Demand forecast + Category revenue ─────────────────────────────
    html.Div([

        # Forecast chart
        html.Div([
            html.H3('Demand Forecast — SARIMA(0,1,2)(1,1,1,26)',
                    style={'fontSize':'15px','fontWeight':'600',
                           'color':C['primary'],'margin':'0 0 12px'}),
            html.Div([
                html.Label('Forecast horizon (weeks):',
                           style={'fontSize':'12px','color':'#666'}),
                dcc.Slider(id='horizon-slider', min=4, max=20,
                           step=4, value=12,
                           marks={4:'4',8:'8',12:'12',16:'16',20:'20'}),
            ], style={'marginBottom':'12px'}),
            dcc.Graph(id='forecast-chart', style={'height':'320px'}),
        ], style={'background':C['card'],'borderRadius':'10px',
                  'padding':'20px','flex':'2',
                  'boxShadow':'0 1px 4px rgba(0,0,0,0.08)'}),

        # Category revenue
        html.Div([
            html.H3('Revenue by Category (Top 10)',
                    style={'fontSize':'15px','fontWeight':'600',
                           'color':C['primary'],'margin':'0 0 12px'}),
            dcc.Graph(id='category-chart',
                      figure=px.bar(
                          top_categories.sort_values('revenue'),
                          x='revenue', y='category', orientation='h',
                          color='revenue', color_continuous_scale='Blues',
                          labels={'revenue':'Revenue (R$)','category':''},
                      ).update_layout(
                          margin=dict(l=0,r=0,t=0,b=0),
                          coloraxis_showscale=False,
                          plot_bgcolor='white', paper_bgcolor='white',
                          height=320,
                      ),
                      style={'height':'320px'}),
        ], style={'background':C['card'],'borderRadius':'10px',
                  'padding':'20px','flex':'1',
                  'boxShadow':'0 1px 4px rgba(0,0,0,0.08)'}),

    ], style={'display':'flex','gap':'16px','marginBottom':'16px'}),

    # ── Row 2: Delivery trend + Seller risk ───────────────────────────────────
    html.Div([

        # Monthly late delivery trend
        html.Div([
            html.H3('Monthly Late Delivery Rate',
                    style={'fontSize':'15px','fontWeight':'600',
                           'color':C['primary'],'margin':'0 0 12px'}),
            dcc.Graph(id='delivery-trend',
                      figure=px.line(
                          master.groupby('year_month')['late_delivery']
                                .mean().reset_index()
                                .rename(columns={'late_delivery':'late_rate'}),
                          x='year_month', y='late_rate',
                          markers=True,
                          labels={'year_month':'Month',
                                  'late_rate':'Late Rate'},
                      ).update_traces(
                          line_color=C['danger'],
                          fill='tozeroy',
                          fillcolor='rgba(231,76,60,0.1)'
                      ).update_layout(
                          margin=dict(l=0,r=0,t=0,b=0),
                          plot_bgcolor='white', paper_bgcolor='white',
                          height=280, yaxis_tickformat='.0%',
                      ),
                      style={'height':'280px'}),
        ], style={'background':C['card'],'borderRadius':'10px',
                  'padding':'20px','flex':'1',
                  'boxShadow':'0 1px 4px rgba(0,0,0,0.08)'}),

        # Seller risk scatter
        html.Div([
            html.H3('Seller Risk Map',
                    style={'fontSize':'15px','fontWeight':'600',
                           'color':C['primary'],'margin':'0 0 12px'}),
            dcc.Graph(id='seller-risk',
                      figure=px.scatter(
                          seller_risk,
                          x='late_rate', y='avg_actual_days',
                          size='total_orders',
                          color='risk_tier',
                          color_discrete_map={
                              'Low Risk'   : C['success'],
                              'Medium Risk': C['warning'],
                              'High Risk'  : C['danger'],
                          },
                          hover_data=['seller_id','risk_score'],
                          labels={'late_rate'  : 'Late Rate',
                                  'avg_actual_days': 'Avg Delivery Days',
                                  'risk_tier'  : 'Risk Tier'},
                      ).update_layout(
                          margin=dict(l=0,r=0,t=0,b=0),
                          plot_bgcolor='white', paper_bgcolor='white',
                          height=280,
                      ),
                      style={'height':'280px'}),
        ], style={'background':C['card'],'borderRadius':'10px',
                  'padding':'20px','flex':'1',
                  'boxShadow':'0 1px 4px rgba(0,0,0,0.08)'}),

    ], style={'display':'flex','gap':'16px','marginBottom':'16px'}),

    # ── Row 3: Inventory table + Weekly demand ────────────────────────────────
    html.Div([

        # Inventory parameters
        html.Div([
            html.H3('Inventory Optimisation Parameters',
                    style={'fontSize':'15px','fontWeight':'600',
                           'color':C['primary'],'margin':'0 0 12px'}),
            dash_table.DataTable(
                data=inventory.to_dict('records'),
                columns=[{'name': c, 'id': c} for c in inventory.columns],
                style_cell={'fontSize':'13px','padding':'10px 14px',
                            'fontFamily':'Segoe UI, sans-serif',
                            'textAlign':'left'},
                style_header={'backgroundColor':C['primary'],
                              'color':'white','fontWeight':'600',
                              'fontSize':'13px'},
                style_data_conditional=[{
                    'if': {'row_index': 'odd'},
                    'backgroundColor': '#F8F9FA'
                }],
            ),
        ], style={'background':C['card'],'borderRadius':'10px',
                  'padding':'20px','flex':'1',
                  'boxShadow':'0 1px 4px rgba(0,0,0,0.08)'}),

        # Weekly demand history
        html.Div([
            html.H3('Weekly Demand History',
                    style={'fontSize':'15px','fontWeight':'600',
                           'color':C['primary'],'margin':'0 0 12px'}),
            dcc.Graph(id='weekly-demand',
                      figure=go.Figure([
                          go.Scatter(
                              x=weekly_orders.index,
                              y=weekly_orders.values,
                              fill='tozeroy',
                              fillcolor='rgba(41,128,185,0.1)',
                              line=dict(color=C['accent'], width=2),
                              name='Weekly orders',
                          ),
                          go.Scatter(
                              x=weekly_orders.index,
                              y=weekly_orders.rolling(4).mean(),
                              line=dict(color=C['warning'],
                                        width=2.5, dash='dash'),
                              name='4-week MA',
                          ),
                      ]).update_layout(
                          margin=dict(l=0,r=0,t=0,b=0),
                          plot_bgcolor='white', paper_bgcolor='white',
                          height=280, legend=dict(x=0, y=1),
                      ),
                      style={'height':'280px'}),
        ], style={'background':C['card'],'borderRadius':'10px',
                  'padding':'20px','flex':'2',
                  'boxShadow':'0 1px 4px rgba(0,0,0,0.08)'}),

    ], style={'display':'flex','gap':'16px'}),

])

# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('forecast-chart', 'figure'),
    Input('horizon-slider', 'value')
)
def update_forecast(horizon):
    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=weekly_orders.index[-30:],
        y=weekly_orders.values[-30:],
        name='Historical',
        line=dict(color=C['primary'], width=2),
    ))

    if has_forecast:
        try:
            fc      = model.get_forecast(steps=horizon)
            fc_mean = fc.predicted_mean
            fc_ci   = fc.conf_int()

            fig.add_trace(go.Scatter(
                x=fc_mean.index, y=fc_mean.values,
                name='Forecast',
                line=dict(color=C['danger'], width=2.5, dash='dash'),
            ))
            fig.add_trace(go.Scatter(
                x=list(fc_ci.index) + list(fc_ci.index[::-1]),
                y=list(fc_ci.iloc[:,1]) + list(fc_ci.iloc[:,0][::-1]),
                fill='toself',
                fillcolor='rgba(231,76,60,0.12)',
                line=dict(color='rgba(0,0,0,0)'),
                name='95% CI',
            ))
        except:
            pass

    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        plot_bgcolor='white', paper_bgcolor='white',
        height=320,
        legend=dict(x=0, y=1),
        yaxis_title='Weekly Orders',
    )
    return fig


if __name__ == '__main__':
    app.run(debug=True)