
from email.message import EmailMessage
import mailbox

emails = [
    ("Project Meeting Tomorrow", "Our project meeting is scheduled for tomorrow at 10 AM. Please review the project report.", "team@example.com"),
    ("Monthly Electricity Bill", "Your electricity bill for this month is ready. Please log in to view your payment details.", "billing@example.com"),
    ("Family Dinner This Weekend", "We are planning a family dinner this Saturday. Please let us know if you can join us.", "family@example.com"),
    ("You Won a Free Prize!", "Congratulations! You have won $10,000. Click here immediately to claim your reward.", "offers@example.com"),
    ("Urgent Account Verification", "Your account will be suspended. Verify your account immediately to avoid losing access.", "rewards@example.com")
]

mbox = mailbox.mbox("sample_emails.mbox")

for subject, body, sender in emails:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = "user@example.com"
    msg["Subject"] = subject
    msg.set_content(body)

    mbox.add(msg)

mbox.flush()
mbox.close()

print("Created sample_emails.mbox with 5 emails.")
