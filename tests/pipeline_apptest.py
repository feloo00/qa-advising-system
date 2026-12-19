from streamlit.testing.v1 import AppTest
at = AppTest.from_file("../app.py", default_timeout=600).run()
for page in ["Overview", "Analytics Dashboard", "Performance Patterns", "Academic Advisor", "Data Pipeline"]:
    at.sidebar.radio[0].set_value(page).run()
    print(page, [e.value for e in at.exception])
