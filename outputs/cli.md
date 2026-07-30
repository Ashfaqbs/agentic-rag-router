# Sample CLI Run

Illustrative example (genericized — not real company data). Demonstrates both
routing paths: RAG (document-grounded answers, citing source PDFs) and TOOL
(MCP tool calls for arithmetic and current time).

```
$ python main.py
RAG + MCP Orchestrator — ask a question (type 'exit' to quit)

You: What is the background verification process for new hires?
[Classified question as RAG]

Assistant: The background verification (BGV) process for new hires is outlined in **BGV_Application_Format.pdf** and consists of the following steps:

1. **Create an account** on the verification portal and select the applicant option.
2. **Enter your mobile number** (the one the BGV team should contact).
3. **Enter the OTP** you receive and submit.
4. **Read the instructions** carefully before proceeding.
5. **Set the location** to your country.
6. **Provide consent** and click **OK**.
7. **Type your full name** at the end of the page.
8. **Fill in personal details** accurately.
9. **Enter 7 years of address history** (present address to the oldest), then click **Next**.
10. **Provide employment history for the last 5 years** (company name, designation, start & end dates as per relieving letters) and authorize contact with former employers.
11. **Enter your highest education qualification** (only the one for which you have proper documents).

After completing the online form, on your joining date you must bring all original documents, photographs, and copies of educational certificates, relieving letters, address proof, and government ID as required by the company.

*Source: BGV_Application_Format.pdf*

You: What is 15 times 8?
[Classified question as TOOL]

Assistant: 120

You: What is the new hire relocation policy?
[Classified question as RAG]

Assistant: The **New-Hire Relocation Policy** (*Relocation_Guidelines.pdf*) provides a one-time relocation allowance for a single employee, covering documented moving expenses.

Key elements of the policy:

| Aspect | Details |
|--------|---------|
| **Claim Period** | Must be claimed within one year of the Date of Joining, unless a special condition applies. |
| **Payment Method** | Reimbursements are only via approved expense claims; cash transactions are not accepted. |
| **Documentation Required** | Bills for all requested reimbursements, proof of payment, and relocation reimbursement approval (manager/HR). |
| **Approval Workflow** | Employee submits bills to manager -> manager forwards to HR -> finance team gives final approval. |
| **Installments** | The benefit can be paid in up to two installments, each pre-approved by HR. |
| **Vehicle Relocation** | Reimbursement is provided for moving one vehicle to the new work location; registration/insurance/pollution-check costs are not covered. |
| **Recovery Clause** | If the employee leaves the company within 12 months of the Date of Hire, the reimbursed amount is recovered from the employee. |

*Source: Relocation_Guidelines.pdf*

You: What time is it right now?
[Classified question as TOOL]

Assistant: It is 02:50:55 UTC on 2026-07-30.

You: exit
```
