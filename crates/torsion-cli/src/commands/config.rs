use crate::config::KEYS;
use crate::{commands, paths};
use anyhow::{Result, bail};
use clap::{Parser, Subcommand};

#[derive(Parser)]
pub struct Args {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Set a key (`none` clears it).
    Set { key: String, value: String },
    /// Print a key's value.
    Get { key: String },
    /// Print the config file's path.
    Path,
}

pub fn run(args: Args) -> Result<()> {
    match args.action {
        Action::Set { key, value } => {
            let path = paths::config_path();
            let mut cfg = commands::load_config_for_save()?;
            cfg.set(&key, &value)?;
            cfg.save(&path)?;
        }
        Action::Get { key } => {
            if !KEYS.contains(&key.as_str()) {
                bail!("unknown key '{key}'");
            }
            let cfg = commands::load_config()?;
            println!("{}", cfg.get(&key).unwrap_or_else(|| "none".into()));
        }
        Action::Path => println!("{}", paths::config_path().display()),
    }
    Ok(())
}
