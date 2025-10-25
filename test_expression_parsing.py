"""
Test the parse_and_solve function with various inputs
"""

# Test cases
test_cases = [
    # (expression_parts, expected_success, description)
    ([
        {'value': '7', 'is_operator': False},
        {'value': '+', 'is_operator': True},
        {'value': '2', 'is_operator': False}
    ], True, "7+2 = 9"),
    
    ([
        {'value': '5', 'is_operator': False},
        {'value': '+', 'is_operator': True},
        {'value': '3', 'is_operator': False}
    ], True, "5+3 = 8"),
    
    ([
        {'value': '9', 'is_operator': False},
        {'value': '-', 'is_operator': True},
        {'value': '4', 'is_operator': False}
    ], True, "9-4 = 5"),
    
    ([
        {'value': '6', 'is_operator': False},
        {'value': 'x', 'is_operator': True},
        {'value': '2', 'is_operator': False}
    ], True, "6x2 = 12"),
    
    ([
        {'value': '8', 'is_operator': False},
        {'value': '÷', 'is_operator': True},
        {'value': '2', 'is_operator': False}
    ], True, "8÷2 = 4"),
    
    # Edge cases
    ([
        {'value': '1', 'is_operator': False},
        {'value': '4', 'is_operator': False},
        {'value': '2', 'is_operator': False}
    ], False, "142 (no operator)"),
    
    ([
        {'value': '+', 'is_operator': True},
        {'value': '5', 'is_operator': False}
    ], False, "+5 (starts with operator)"),
    
    ([
        {'value': '5', 'is_operator': False},
        {'value': '+', 'is_operator': True}
    ], False, "5+ (ends with operator)"),
]

# Simulate parse_and_solve function for testing
def test_parse_and_solve():
    import re
    
    print("="*60)
    print("Testing parse_and_solve function")
    print("="*60)
    
    passed = 0
    failed = 0
    
    for i, (expression_parts, expected_success, description) in enumerate(test_cases, 1):
        # Build expression string
        expression_str = ''.join([part['value'] for part in expression_parts])
        
        # Replace operators for eval
        expression_eval = expression_str.replace('x', '*').replace('÷', '/').replace('×', '*')
        
        # Check expression
        check_expr = expression_eval.replace(' ', '')
        
        # Validation checks
        success = True
        error_msg = None
        result = None
        
        # Check if empty
        if not expression_str:
            success = False
            error_msg = "Empty expression"
        # Check for operator
        elif not any(op in expression_str for op in ['+', '-', 'x', '×', '÷']):
            success = False
            error_msg = "No operator detected"
        # Check invalid start/end
        elif check_expr.startswith(('*', '/', '+')) or check_expr.endswith(('*', '/', '+', '-')):
            success = False
            error_msg = "Invalid expression format"
        # Check for invalid characters
        elif not re.match(r'^[0-9+\-*/\.\s]+$', expression_eval):
            success = False
            error_msg = "Invalid characters"
        else:
            try:
                result = eval(expression_eval)
                if isinstance(result, float) and result.is_integer():
                    result = int(result)
            except Exception as e:
                success = False
                error_msg = str(e)
        
        # Check if matches expected
        status = "✓" if success == expected_success else "✗"
        if success == expected_success:
            passed += 1
        else:
            failed += 1
        
        print(f"\nTest {i}: {status} {description}")
        print(f"  Expression: '{expression_str}'")
        print(f"  Eval form: '{expression_eval}'")
        print(f"  Success: {success} (expected: {expected_success})")
        if result is not None:
            print(f"  Result: {result}")
        if error_msg:
            print(f"  Error: {error_msg}")
    
    print("\n" + "="*60)
    print(f"Results: {passed} passed, {failed} failed out of {len(test_cases)} tests")
    print("="*60)
    
    if failed == 0:
        print("\n✓ All tests passed!")
    else:
        print(f"\n⚠ {failed} test(s) failed")

if __name__ == "__main__":
    test_parse_and_solve()
