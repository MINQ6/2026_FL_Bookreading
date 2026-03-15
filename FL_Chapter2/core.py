class Calculator:

    def __init__(self) -> None:
        self.result: float = 0.0

    def add(self, value: float) -> float:
        self.result += value
        return self.result

    def subtract(self, value: float) -> float:
        self.result -= value
        return self.result

    def multiply(self, value: float) -> float:
        self.result *= value
        return self.result

    def divide(self, value: float) -> float:
        if value == 0:
            raise ValueError("0으로 나눌 수 없음")
        self.result /= value
        return self.result

    # 디버깅을 위한 출력
    def debug_print(self) -> None:
        print(f"Current result: {self.result}")
