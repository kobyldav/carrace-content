extends SceneTree
# Runs rivals on a circuit without a screen and sends them to the pits.
# Copy to tools/ of the game, put the circuit in the user folder as
# singapore_2020.zip and a car as custom_formula.glb, then:
#   godot --headless --fixed-fps 60 --path . --script res://tools/test_race.gd -- seconds [pit_at]
# At pit_at seconds every rival gets a broken floor, so that all want to stop.

func _init()->void:
	run.call_deferred()

func run()->void:
	var args:=OS.get_cmdline_user_args()
	var limit:float=float(args[0])
	var pit_at:float=float(args[1]) if args.size()>1 else -1.0
	set_meta("carrace_launch",{"mode":"practice"})
	change_scene_to_file("res://driving_session.tscn")
	await scene_changed
	var game:Node=current_scene.game
	while game.booting:
		await process_frame
	game.start_race()
	while game.race_route_wait:
		await process_frame
	var race=game.race
	for i in 20:          # the first tick of the race sets up the pits
		await physics_frame
	print("RACE ",game.race_notice.text," rivals ",race.bots.size()," pits ",race.pit_available," bays ",race.pit_bays.size())
	# Nobody drives the player's car: hold it above the road, out of the way.
	game.car.freeze=true
	var home:Vector3=game.car.global_position+Vector3.UP*40.0
	var laps:Dictionary={}
	var stops:Dictionary={}
	var inside:Dictionary={}
	var stood:Dictionary={}
	var ticks:int=Engine.physics_ticks_per_second
	var hurt:=false
	for tick in int(limit*ticks):
		await physics_frame
		game.car.global_position=home
		var time:float=float(tick)/ticks
		if not hurt and pit_at>=0.0 and time>pit_at:
			hurt=true
			for bot in race.bots:
				bot.damage.health[4]=0.4
				bot.damage.clean=false
		for bot in race.bots:
			var name:int=bot.ident
			if bot.lap!=laps.get(name,0):
				laps[name]=bot.lap
				print("LAP bot ",name," lap ",bot.lap," last ",snappedf(bot.last_lap,0.01)," at ",snappedf(time,0.1))
			var pit:bool=bot.pit_path!=null
			if pit!=inside.get(name,false):
				inside[name]=pit
				print("PIT bot ",name," ","in" if pit else "out"," at ",snappedf(time,0.1))
			if bot.pit_stops!=stops.get(name,0):
				stops[name]=bot.pit_stops
			stood[name]=stood.get(name,0)+1 if bot.speed<1.0 and not pit and time>15.0 else 0
			if stood[name]==ticks*8:
				print("STOOD bot ",name," at s ",snappedf(bot.s,1.0)," time ",snappedf(time,0.1)," fate ",bot.get("fate"))
	for bot in race.bots:
		print("END bot ",bot.ident," lap ",bot.lap," best ",snappedf(bot.best_lap,0.01)," stops ",bot.pit_stops," stuck ",snappedf(bot.max_stuck_time,0.1)," spins ",bot.spin_events," s ",snappedf(bot.s,1.0)," fate ",bot.get("fate"))
	quit()
