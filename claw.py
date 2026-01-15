"""
Claw Servo Control
"""

from raven import Raven

# Configuration - adjust these based on your claw
SERVO_CHANNEL = Raven.ServoChannel.CH1
OPEN_POSITION = 90      # Adjust if open/close are reversed
CLOSE_POSITION = -90

_raven = None

def _init():
    global _raven
    if _raven is not None:
        return
    _raven = Raven()
    open_claw()  # Start open
    print("Claw ready!")


def set_position(degrees):
    """Set claw to specific position (-90 to 90)."""
    _init()
    degrees = max(-90, min(90, degrees))
    _raven.set_servo_position(SERVO_CHANNEL, degrees)


def open_claw():
    """Fully open the claw."""
    _init()
    _raven.set_servo_position(SERVO_CHANNEL, OPEN_POSITION)


def close_claw():
    """Fully close the claw."""
    _init()
    _raven.set_servo_position(SERVO_CHANNEL, CLOSE_POSITION)


if __name__ == "__main__":
    print("Claw Control")
    print("Commands:")
    print("  o        - Open")
    print("  c        - Close")
    print("  <number> - Set position (-90 to 90)")
    print("  q        - Quit")
    print()
    
    _init()
    
    while True:
        try:
            cmd = input("> ").strip().lower()
            
            if cmd == 'q':
                break
            elif cmd == 'o':
                open_claw()
                print("Opened")
            elif cmd == 'c':
                close_claw()
                print("Closed")
            else:
                pos = float(cmd)
                set_position(pos)
                print(f"Set to {pos}")
                
        except ValueError:
            print("Enter 'o', 'c', a number, or 'q'")
        except KeyboardInterrupt:
            break
    
    print("Done!")
