import uuid

class GatewayError(Exception):
    pass

class FakeGateway:
    def __init__(self):
        self.fail_refund = False
        self.refunds: list[tuple[str, float, str]] = []

    async def create_payment(self, order_id, amount: float, method: str) -> str:
        return f"{method.upper()}-{uuid.uuid4().hex[:10]}"

    async def refund(self, payment_ref: str, amount: float, method: str) -> str:
        if self.fail_refund:
            raise GatewayError("gateway down")
        self.refunds.append((payment_ref, amount, method))
        return f"RF-{uuid.uuid4().hex[:10]}"

gateway = FakeGateway()
