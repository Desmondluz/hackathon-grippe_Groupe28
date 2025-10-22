
import plotly.express as px

def line(df, x, y, color=None, title=""):
    fig = px.line(df, x=x, y=y, color=color, markers=True, title=title)
    fig.update_layout(legend_title_text=None, margin=dict(l=10,r=10,t=50,b=10))
    return fig

def bar(df, x, y, color=None, title=""):
    fig = px.bar(df, x=x, y=y, color=color, title=title)
    fig.update_layout(legend_title_text=None, margin=dict(l=10,r=10,t=50,b=10))
    return fig
