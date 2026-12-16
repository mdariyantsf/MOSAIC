Privacy and data handling
MOSAIC does not require registration, an email address, or an API key.
Quiz attempts are stored locally in user_data/<pseudonymous-id>.json.
The progress record contains lesson ID, score, total question count, and timestamp.
Free-text explanations and pasted notes are processed in the running app and are not written to the progress file by the current code.
No learner text is sent to a remote model or analytics service by this application.
The app uses a pseudonymous ID; users should not enter real names, contact details, school identifiers, or sensitive personal information.
Deleting a progress record in the app removes that local JSON file. Deleting the project folder also removes local data stored inside it.
If deployed publicly, hosting logs, backups, and platform telemetry require a separate privacy review. This local prototype makes no claims about third-party hosting policies.
