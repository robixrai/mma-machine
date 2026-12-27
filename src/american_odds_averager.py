"""Interactive two-price American odds averager. No external packages required."""

def implied(odds):
    if -100 < odds < 100:
        raise ValueError('American odds must be <= -100 or >= +100.')
    return -odds / (100 - odds) if odds < 0 else 100 / (100 + odds)


def american(prob):
    return -100 * prob / (1 - prob) if prob > 0.5 else 100 * (1 - prob) / prob


def get_odds(label):
    while True:
        text = input(f'{label} (e.g. -150 or +130, blank to cancel): ').strip()
        if not text:
            return None
        try:
            value = float(text)
            if not (-100 >= value or value >= 100):
                raise ValueError()
            if not -1e12 < value < 1e12:
                raise ValueError()
            return value
        except ValueError:
            print('Invalid odds. Enter a number <= -100 or >= +100.')


def main():
    while True:
        print('\n' + '=' * 44)
        print('       AMERICAN ODDS AVERAGER')
        print('=' * 44)
        print('1. Average two American odds')
        print('2. Exit')
        choice = input('Choose: ').strip()
        if choice == '2':
            print('Goodbye!')
            break
        if choice != '1':
            print('Choose 1 or 2.')
            continue
        first = get_odds('First odds')
        if first is None:
            continue
        second = get_odds('Second odds')
        if second is None:
            continue
        p1, p2 = implied(first), implied(second)
        avg = (p1 + p2) / 2
        result = american(avg)
        print('\n--- RESULT ---')
        print(f'Input: {first:+g} and {second:+g}')
        print(f'Average implied probability: {avg:.4%}')
        print(f'Average American odds: {result:+.2f}')
        print(f'Rounded American odds: {round(result):+d}')
        print('Note: estimated average, not an observed bookmaker price.')
        input('\nPress Enter to return to the menu...')


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print('\nGoodbye!')
