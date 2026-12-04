import ambr as am


class Walker(am.Agent):
    def step(self):
        self.x += 1


class Walk(am.Model):
    def setup(self):
        self.add_agents(100, agent_class=Walker, x=0)

    def step(self):
        self.agents.step()


model = Walk({"steps": 3, "seed": 1, "show_progress": False})
model.run()
assert model.agents_df["x"].to_list() == [3] * 100
