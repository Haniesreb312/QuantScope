# QuantScope public demo

Use a Render Hobby workspace with no payment method and available free hours. The [Blueprint](../render.yaml) requests one Free Docker web service. Do not select paid upgrades, attach a disk or create a managed database. If the confirmation screen shows any charge or requires billing details, stop.

1. Merge the reviewed GitHub branch after the demo smoke job passes.
2. Open [Render](https://dashboard.render.com/), choose New, then Blueprint, and connect the QuantScope repository on main.
3. Review the single free service before applying. Automatic deploys are disabled. Future releases require a manual deploy.
4. Open the assigned URL and check /health and /ready. Confirm the synthetic data notice, 15 assets and 19,560 records. Refresh /ml directly and run a forecast. Test /market and run an analysis.
5. If verification fails, suspend or delete the demo and review the build and runtime logs. Redeploy a previously verified commit if available.

The database lives inside the disposable container, listens on a private Unix socket and starts from a clean synthetic snapshot prepared during the Docker build. The generator refuses to seed nonempty tables. No local database credentials or private financial records belong in the demo. There is one API process with one calculation slot and a 1,000-path simulation limit.

Free services can sleep after inactivity. The first request can take longer while the database initializes. Long model research runs can also time out under constrained CPU. This is a portfolio demonstration without user accounts, persistent storage or a production availability commitment. Review [Render free limits](https://render.com/docs/free) before launch.
