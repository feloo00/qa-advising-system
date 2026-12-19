import sys
from streamlit.testing.v1 import AppTest

def exc(at): return [e.value for e in at.exception]

at = AppTest.from_file("../app.py", default_timeout=600).run()
at.sidebar.radio[0].set_value("Data Lab").run()
print("open:", exc(at))
[x for x in at.selectbox if x.label.startswith("…or try")][0].set_value("Messy demo (customer churn)").run()
[x for x in at.button if x.label == "Load example"][0].click().run()
print("loaded:", exc(at), [t.label for t in at.tabs][:3])
[x for x in at.button if "recommended" in x.label][0].click().run()
print("cleaned:", exc(at), at.success[0].value if at.success else None)
# preprocessing target
tg = [x for x in at.selectbox if x.label.startswith("Target")][0]
tg.set_value("churn").run()
print("target:", exc(at))
[x for x in at.button if x.label == "Preview transformed features"][0].click().run()
print("preview:", exc(at))
[x for x in at.button if "Train and compare" in x.label][0].click().run()
print("train:", exc(at), [e.value for e in at.error])
[x for x in at.button if "feature importance" in x.label][0].click().run()
print("importance:", exc(at))
[x for x in at.button if x.label == "Predict"][0].click().run()
print("predict:", exc(at), [s.value for s in at.success][-1])
[x for x in at.button if "Generate analysis report" in x.label][0].click().run()
print("report:", exc(at), [s.value for s in at.success][-1])
