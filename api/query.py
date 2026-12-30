from public_api import new_app, query

app = new_app()
app.add_api_route("/api/query", query, methods=["POST"])
