import plotly.express as px
import pandas as pd

def bar_chart(df, col):
    value_counts = df[col].value_counts().reset_index()
    value_counts.columns = [col, 'count']
    fig = px.bar(
        value_counts,
        x=col, y='count',
        title=f"Distribution of {col}",
        color=col,
        labels={col: col, 'count': 'Count'}
    )
    return fig

def histogram_chart(df, col):
    fig = px.histogram(
        df, x=col,
        title=f"Histogram of {col}",
        color_discrete_sequence=['#636EFA']
    )
    return fig

def box_plot(df, col):
    fig = px.box(
        df, y=col,
        title=f"Box Plot of {col} (Outlier Detection)",
        color_discrete_sequence=['#EF553B']
    )
    return fig

def correlation_heatmap(df):
    numeric_df = df.select_dtypes(include='number')
    if numeric_df.shape[1] < 2:
        return None
    fig = px.imshow(
        numeric_df.corr(),
        text_auto=True,
        title="Correlation Heatmap",
        color_continuous_scale='RdBu_r'
    )
    return fig

def pie_chart(df, col):
    fig = px.pie(
        df, names=col,
        title=f"Pie Chart of {col}"
    )
    return fig