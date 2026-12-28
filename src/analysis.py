"""Historical rates for the IBM sample, independent of model predictions."""
import pandas as pd

GROUPS = {"Contract": "Contract", "Internet service": "InternetService",
          "Payment method": "PaymentMethod", "Tenure (months)": "tenure"}


def summarize(rows, dimension):
    values = rows[GROUPS[dimension]]
    if values.name == "tenure":
        values = pd.cut(values, [-1, 6, 12, 24, 48, float("inf")],
                        labels=["0–6", "7–12", "13–24", "25–48", "49+"])
    left = rows.Churn.eq("Yes")
    return (left.groupby(values.rename("Group"), observed=True)
            .agg(Customers="size", Left="sum", Rate="mean").reset_index())
