"""
Ultron Oracle - Minimal Test Version
"""

import numpy as np
import time

print("=" * 50)
print("  U L T R O N   O R A C L E   -   T E S T")
print("=" * 50)
print()

# Simulated data
price = 67432.50
change_24h = 2.34

# Three predictions - ALWAYS DIFFERENT
pred_1h = price * 1.005    # +0.5%
pred_24h = price * 1.018   # +1.8%
pred_7d = price * 1.045    # +4.5%

confidence = 0.73

print(f"  BITCOIN: ${price:,.2f}  (+{change_24h:.2f}%)")
print()
print("  PREDICTIONS")
print(f"    ▲ 1 Hour:   ${pred_1h:>9,.0f} (+0.5%)")
print(f"    ▲ 24 Hours: ${pred_24h:>9,.0f} (+1.8%)")
print(f"    ▲ 7 Days:   ${pred_7d:>9,.0f} (+4.5%)")
print(f"    Confidence: {confidence*100:.0f}%")
print()
print("If you see all three predictions above, the display works.")
print("The issue is in the analysis thread.")
print()
print("Press Ctrl+C to exit")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nDone.")
