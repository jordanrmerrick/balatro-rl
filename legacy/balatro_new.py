import jsonschema
import random


class GameFailed(Exception):
	def __init__(self):
		pass


class Shop:
	def __init__(self, game):
		self.game = game

	def open(self):
		pass


class Card:
	def __init__(self, v, score, enhancement=None, edition=None, stamp=None):
		self.v = v
		self.score = score
		self.enhancement = enhancement
		self.edition = edition
		self.stamp = stamp


class Ante:
	def __init__(self, blinds):
		self.blinds = blinds

	def run(self, game):
		for blind in blinds:
			passed = blind.run(game)
			if not passed:
				raise GameFailed()
			game.shop.open()


class Game:
	def __init__(self):
		self.shop = Shop(self)
		self.antes = []

	def add_ante(self, ante):
		self.antes.append(ante)

	def run(self):
		self.game_started = False

		for ante in self.antes:
			ante.run(self)

	def open_shop(self):
		self.shop.open()


class Blind:
	def __init__(self, required_score, modifiers=None):
		self.required_score = required_score
		self.modifiers = modifiers

	def run(self, game):

		return True


class Deck:
	def __init__(self, cards):
		this.cards = cards

	def randomized_copy(self):
		ls = []

		for card in cards:
			ls.append(card)

		random.shuffle(ls)
		return ls


if __name__ == '__main__':
	game = Game()

	blind1 = Blind(100)
	blind2 = Blind(200)
	blind3 = Blind(300)

	blinds = [blind1, blind2, blind3]

	ante = Ante(blinds)

	game.add_ante(ante)

	game.run()
