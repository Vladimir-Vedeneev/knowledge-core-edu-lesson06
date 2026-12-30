from public_api import documents, new_app

app = new_app()
app.add_api_route("/api/documents", documents, methods=["GET"])
