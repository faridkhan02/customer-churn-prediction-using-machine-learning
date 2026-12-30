"""Historical rates for the IBM sample, independent of model predictions."""
from src.features import DERIVED_COLUMNS, engineer_features, tenure_group

GROUPS = {"Contract": "Contract", "Internet service": "InternetService",
          "Payment method": "PaymentMethod", "Tenure (months)": "tenure",
          "Number of services": "TotalServices", "Support services": "SupportServiceCount",
          "Automatic payment": "AutoPayment", "First six months": "IsNewCustomer",
          "Contract and internet service": "ContractInternetInteraction"}


def summarize(rows, dimension):
    name = GROUPS[dimension]
    values = engineer_features(rows)[name] if name in DERIVED_COLUMNS else rows[name]
    if values.name == "tenure":
        values = tenure_group(values)
    elif name in ("AutoPayment", "IsNewCustomer"):
        values = values.map({0: "No", 1: "Yes"})
    left = rows.Churn.eq("Yes")
    return (left.groupby(values.rename("Group"), observed=True)
            .agg(Customers="size", Left="sum", Rate="mean").reset_index())
