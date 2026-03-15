from calculator.core import Calculator

def run_app():
    calc = Calculator()
    
    # 누적 연산 예시
    print(f"초기값: {calc.result}")
    print(f"10 더하기: {calc.add(10)}")
    print(f"5 빼기: {calc.subtract(5)}")
    print(f"2 곱하기: {calc.multiply(2)}")
    
    try:
        print(f"0 나누기 시도: {calc.divide(0)}")
    except ValueError as e:
        print(f"에러 발생: {e}")

if __name__ == "__main__":
    run_app()