from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def load_data(path):
    with pd.ExcelFile(path) as book:
        monthly = book.parse('raw_monthly_AUD_INR')
        inflation = book.parse('raw_annual_AUD_INR')
    monthly['Date'] = pd.to_datetime(monthly['Date'])
    monthly['S'] = monthly['INR_per_USD'].astype(float) / monthly['AUD_per_USD'].astype(float)
    monthly['Year'] = monthly['Date'].dt.year
    annual = (monthly.loc[monthly.Year.between(2012, 2025)]
              .groupby('Year')[['S', 'India_3M_Rate', 'Australia_3M_Rate']].mean()
              .join(inflation.set_index('Year'), how='inner', validate='one_to_one')
              .sort_index().astype(float))
    return monthly, annual


def calculate_ppp(annual, base):
    data = annual.copy()
    growth = (1 + data.India_Inflation / 100) / (1 + data.Australia_Inflation / 100)
    index = growth.cumprod()
    data['PPP'] = data.at[base, 'S'] * (index / index.loc[base])
    data['Gap'] = (data.S / data.PPP - 1) * 100
    return data


def classify(gap, threshold):
    if gap > threshold:
        return 'AUD Overvalued / INR Undervalued', 'red', '#dc2626'
    if gap < -threshold:
        return 'AUD Undervalued / INR Overvalued', 'green', '#168354'
    return 'Fairly Valued', 'gray', '#828a97'


def calculate_carry(monthly):
    d = monthly.sort_values('Date').set_index('Date').copy()
    s, i, a = d.S, d.India_3M_Rate, d.Australia_3M_Rate
    h = 0.25
    d['Yield'] = i - a
    d['SpotChange'] = (s / s.shift(12) - 1) * 100
    d['UIP'] = d.Yield - d.SpotChange
    d['Forward'] = s * (1 + i * h / 100) / (1 + a * h / 100)
    d['Premium'] = (d.Forward / s - 1) / h * 100
    d['CIP'] = d.Premium - d.Yield
    d['Carry3M'] = (s * (1 + i * h / 100) / s.shift(-3) - (1 + a * h / 100)) * 100
    d['CarryAnnual'] = d.Carry3M * 4
    r1 = s * (1 + i / 1200) / s.shift(-1) - (1 + a / 1200)
    factors = 1 + r1.shift(1)
    factors.iloc[0] = 1
    d['CarryIndex'] = 100 * factors.cumprod()
    rolling = d.CarryAnnual.rolling(36, min_periods=36)
    sd = rolling.std(ddof=1)
    d['Profitability'] = rolling.mean() / sd.where(sd > 0)
    return d


def render_carry(monthly):
    d = calculate_carry(monthly)
    latest = d.iloc[-1]
    realized = d.CarryAnnual.dropna()
    profit = d.Profitability.dropna()
    st.subheader(f'Monthly snapshot · {latest.name:%B %Y}')
    a, b, c = st.columns(3)
    a.metric('Yield differential', f'{latest.Yield:+.2f} pp', border=True)
    b.metric('Annual spot change', f'{latest.SpotChange:+.2f}%', border=True)
    c.metric('Annualised 3M forward premium', f'{latest.Premium:+.2f}%', border=True)
    a, b, c = st.columns(3)
    a.metric('Latest profitability index', f'{profit.iloc[-1]:.2f}' if not profit.empty else '—', help='36-month rolling mean divided by sample standard deviation.', border=True)
    if not profit.empty:
        a.caption(f'Trade start: {profit.index[-1]:%B %Y}')
    b.metric('Average annualised carry return', f'{realized.mean():+.2f}%', border=True)
    c.metric('Profitable months', f'{realized.gt(0).mean():.1%}', border=True)
    st.caption(f'Carry statistics use {len(realized)} completed 3M trades, dated by entry month. The final three entry months have no realised 3M return.')

    comparison = go.Figure()
    comparison.add_bar(x=d.index, y=d.SpotChange, name='Annual spot change', marker_color='#93b4e8', hovertemplate='%{y:+.2f}%')
    comparison.add_scatter(x=d.index, y=d.Yield, name='Yield differential', mode='lines', line=dict(color='#a43e16', width=2.5), hovertemplate='%{y:+.2f} pp')
    comparison.update_layout(title='Yield differential vs annual spot appreciation/depreciation', xaxis_title='Month (calendar date)', yaxis_title='Percent scale (yield differential in pp)', hovermode='x unified', legend=dict(orientation='h', y=-0.2))
    comparison.update_yaxes(ticksuffix='%')
    st.plotly_chart(comparison, width='stretch')

    for col, title, axis in [('CarryIndex', 'Cumulative carry index', 'Index (base 100)'), ('Profitability', 'Rolling profitability index', '36-month mean / sample SD')]:
        fig = go.Figure(go.Scatter(x=d.index, y=d[col], name=title, showlegend=True, mode='lines', line=dict(color='#2563eb'), hovertemplate='%{x|%b %Y}: %{y:.2f}<extra></extra>'))
        if col == 'Profitability':
            fig.add_hline(y=0, line_dash='dash', line_color='#828a97')
        fig.update_layout(title=title, xaxis_title='Month (calendar date)', yaxis_title=axis, legend=dict(orientation='h', y=-0.2))
        st.plotly_chart(fig, width='stretch')

    st.markdown('#### Do the parity conditions hold?')
    st.markdown(f'**Covered parity:** The forward is CIP-implied, so covered parity holds by construction, not as a test against market quotes. The latest annualised premium minus the yield differential is {latest.CIP:+.3f} pp; the small difference comes from the Australian interest factor in the denominator.')
    st.markdown(f'**Uncovered parity:** The yield differential did not match realised annual spot changes month by month. The mean absolute UIP deviation was {d.UIP.abs().mean():.2f} pp, and completed carry trades averaged {realized.mean():+.2f}% annualised. These are descriptive results, not a formal test of UIP, which concerns expected rather than realised spot changes.')


def render_fisher(annual, tolerance):
    d = annual.copy()
    d['Inflation differential'] = d.India_Inflation - d.Australia_Inflation
    d['Interest differential'] = d.India_3M_Rate - d.Australia_3M_Rate
    d['IFE gap'] = d['Interest differential'] - d['Inflation differential']
    d['India real rate'] = d.India_3M_Rate - d.India_Inflation
    d['Australia real rate'] = d.Australia_3M_Rate - d.Australia_Inflation
    d['Real rate differential'] = d['India real rate'] - d['Australia real rate']
    holds = d['IFE gap'].abs().le(tolerance)
    d['Status'] = holds.map({True: 'Holds', False: 'Deviates'})
    x, y = d['Inflation differential'], d['Interest differential']
    slope = x.cov(y) / x.var()
    intercept = y.mean() - slope * x.mean()
    corr = x.corr(y)
    r2 = corr ** 2

    a, b, c = st.columns(3)
    a.metric('OLS slope', f'{slope:.3f}', border=True)
    b.metric('R-squared', f'{r2:.3f}', border=True)
    c.metric('Years IFE holds', f'{holds.sum()} / {len(d)}', border=True)
    st.caption(f'OLS intercept: {intercept:+.3f} pp · Pearson correlation: {corr:+.3f} · Holds when |IFE gap| ≤ {tolerance:g} pp.')

    bounds = [min(x.min(), y.min()) - 0.5, max(x.max(), y.max()) + 0.5]
    fit_x = [x.min(), x.max()]
    fig = go.Figure()
    fig.add_scatter(x=bounds, y=bounds, mode='lines', name='IFE benchmark (y = x)', line=dict(dash='dash', color='#828a97'), hoverinfo='skip')
    fig.add_scatter(x=fit_x, y=[intercept + slope * v for v in fit_x], mode='lines', name='OLS fit', line=dict(color='#2563eb'))
    for status, color in [('Holds', '#168354'), ('Deviates', '#dc2626')]:
        mask = d.Status.eq(status)
        if mask.any():
            fig.add_scatter(x=x[mask], y=y[mask], text=d.index[mask].astype(str), customdata=d.loc[mask, 'IFE gap'], mode='markers+text', textposition='top center', name=status, marker=dict(color=color, size=9), hovertemplate='%{text}<br>Inflation: %{x:+.2f} pp<br>Interest: %{y:+.2f} pp<br>IFE gap: %{customdata:+.2f} pp<extra>%{fullData.name}</extra>')
    fig.update_layout(title='Interest differential vs. inflation differential', xaxis_title='Inflation differential (pp)', yaxis_title='Interest differential (pp)', legend=dict(orientation='h', y=-0.2), height=540)
    fig.update_xaxes(range=bounds, constrain='domain')
    fig.update_yaxes(range=bounds, scaleanchor='x', scaleratio=1, constrain='domain')
    st.plotly_chart(fig, width='stretch')

    dual = go.Figure()
    dual.add_scatter(x=d.index, y=x, mode='lines+markers', name='Inflation differential', line=dict(color='#2563eb'))
    dual.add_scatter(x=d.index, y=y, mode='lines+markers', name='Interest differential', yaxis='y2', line=dict(color='#9333ea', dash='dash'))
    dual.update_layout(title='Inflation and interest differentials by year', hovermode='x unified', yaxis=dict(title=dict(text='Inflation differential (pp)', font=dict(color='#2563eb')), range=bounds), yaxis2=dict(title=dict(text='Interest differential (pp)', font=dict(color='#9333ea')), overlaying='y', side='right', range=bounds, showgrid=False), legend=dict(orientation='h', y=-0.2))
    dual.update_xaxes(title='Year', dtick=1, tickformat='d')
    st.plotly_chart(dual, width='stretch')

    st.info(f'**Do nominal interest differentials reflect expected inflation differentials?** '
            f'Using realised inflation as a proxy for expected inflation, the fitted relationship has a slope of {slope:.3f} and an intercept of {intercept:+.3f} pp, compared with the IFE benchmark of 1 and 0. '
            f'The regression explains {r2:.1%} of the sample variation in interest differentials, and {holds.sum()} of {len(d)} years are within the selected tolerance. '
            'These are descriptive comparisons: realised inflation can differ from what investors expected, and neither the fitted coefficients nor the tolerance rule constitute a formal test.')
    with st.expander('Annual calculations'):
        cols = ['Inflation differential', 'Interest differential', 'IFE gap', 'India real rate', 'Australia real rate', 'Real rate differential', 'Status']
        st.caption('Rates are in percent; gaps and differentials are in percentage points. All differentials are India minus Australia.')
        st.dataframe(d[cols].round(3), width='stretch')


def main():
    st.set_page_config(page_title='AUD/INR Parity Dashboard', layout='wide')
    monthly, annual = st.cache_data(load_data)(Path(__file__).with_name('raw_data_AUD_INR.xlsx'))
    st.title('AUD/INR Parity Dashboard')
    st.caption('Quote convention: INR per AUD (Indian rupees per Australian dollar). A rising rate means INR depreciation and AUD appreciation.')
    with st.sidebar:
        st.header('PPP settings')
        base = st.selectbox('Base year', annual.index.tolist())
        threshold = st.number_input('Threshold (%)', min_value=0.0, value=5.0, step=0.5)
        st.caption('Actual spot in the selected base year anchors relative PPP. The threshold is symmetric around zero.')
        st.header('Parity & carry assumptions')
        st.markdown('**Horizon:** 3 months (0.25 years). Rates are quoted in % p.a. The cumulative carry index uses 1-month trades.')
        st.markdown('**Forwards:** CIP-implied, not observed AUD/INR forward quotes.')
        st.header('International Fisher Effect settings')
        ife_tolerance = st.slider('IFE gap tolerance (pp)', min_value=0.0, max_value=15.0, value=2.0, step=0.1)
        st.caption('Realised inflation proxies for expected inflation.')
    ppp, carry, fisher = st.tabs(['PPP & Currency Misalignment', 'Interest Rate Parity & Carry Tracker', 'International Fisher Effect'])
    with ppp:
        data = calculate_ppp(annual, base)
        latest = data.iloc[-1]
        label, badge_color, _ = classify(latest.Gap, threshold)
        st.subheader(f'{latest.name} valuation snapshot')
        st.badge(label, color=badge_color)
        a, b, c = st.columns(3)
        a.metric('Actual spot', f'{latest.S:.2f} INR per AUD', border=True)
        b.metric('PPP-implied spot', f'{latest.PPP:.2f} INR per AUD', border=True)
        c.metric('Misalignment', f'{latest.Gap:+.2f}%', border=True)
        st.caption(f'PPP is anchored to actual spot in {base}. If the base year changes, earlier years are backcast so the full 2012–2025 history remains visible.')
        spot = go.Figure()
        for col, name, color, dash in [('S', 'Actual Spot', '#2563eb', 'solid'), ('PPP', 'PPP-Implied Spot', '#9333ea', 'dash')]:
            spot.add_scatter(x=data.index, y=data[col], name=name, mode='lines+markers', line=dict(color=color, dash=dash), hovertemplate='%{y:.2f} INR per AUD')
        spot.update_layout(title='Actual vs. PPP-implied spot', yaxis_title='INR per AUD', hovermode='x unified', legend=dict(orientation='h', y=-0.2))
        spot.update_xaxes(title='Year', dtick=1, tickformat='d')
        st.plotly_chart(spot, width='stretch')

        labels = data.Gap.map(lambda gap: classify(gap, threshold)[0])
        bars = go.Figure()
        for label, color in [('AUD Overvalued / INR Undervalued', '#dc2626'), ('Fairly Valued', '#828a97'), ('AUD Undervalued / INR Overvalued', '#168354')]:
            mask = labels.eq(label)
            bars.add_bar(x=data.index[mask], y=data.Gap[mask], name=label, marker_color=color, hovertemplate='%{x}: %{y:+.2f}%')
        for level in sorted({-threshold, threshold}):
            bars.add_hline(y=level, line_dash='dash', line_color='#828a97', annotation_text=f'{level:+g}%' if level else '0%')
        bars.update_layout(title='Currency misalignment by year', yaxis_title='Misalignment (%)', barmode='overlay', legend=dict(orientation='h', y=-0.2))
        bars.update_xaxes(title='Year', dtick=1, tickformat='d')
        bars.update_yaxes(ticksuffix='%')
        st.plotly_chart(bars, width='stretch')
        st.caption('Red: above the upper threshold · Green: below the lower threshold · Grey: within or exactly on the thresholds.')
    with carry:
        render_carry(monthly)
    with fisher:
        render_fisher(annual, ife_tolerance)


if __name__ == '__main__':
    main()
