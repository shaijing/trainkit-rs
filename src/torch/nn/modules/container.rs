//! Ordered containers for submodules with explicit forward routing.

use std::ops::{Index, IndexMut};

use anyhow::{Result, ensure};
use tch::nn::ModuleT;

/// Stores submodules in insertion order. Build each child with its own
/// numbered `VarStore` path if parameter names should match PyTorch.
#[derive(Debug, Default)]
pub struct ModuleList {
    modules: Vec<Box<dyn ModuleT>>,
}

impl ModuleList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, module: impl ModuleT + 'static) {
        self.modules.push(Box::new(module));
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
    pub fn get(&self, index: usize) -> Option<&dyn ModuleT> {
        self.modules.get(index).map(Box::as_ref)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &dyn ModuleT> {
        self.modules.iter().map(Box::as_ref)
    }
}

impl Index<usize> for ModuleList {
    type Output = dyn ModuleT;

    fn index(&self, index: usize) -> &Self::Output {
        self.modules[index].as_ref()
    }
}

impl IndexMut<usize> for ModuleList {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.modules[index].as_mut()
    }
}

/// Stores named submodules in insertion order. Build each child with a
/// matching named `VarStore` path to register its parameters.
#[derive(Debug, Default)]
pub struct ModuleDict {
    modules: Vec<(String, Box<dyn ModuleT>)>,
}

impl ModuleDict {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the module for a name, retaining its position on replacement.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        module: impl ModuleT + 'static,
    ) -> Result<Option<Box<dyn ModuleT>>> {
        let name = name.into();
        ensure!(
            !name.is_empty() && !name.contains('.'),
            "invalid submodule name"
        );
        if let Some((_, previous)) = self.modules.iter_mut().find(|(key, _)| key == &name) {
            Ok(Some(std::mem::replace(previous, Box::new(module))))
        } else {
            self.modules.push((name, Box::new(module)));
            Ok(None)
        }
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
    pub fn get(&self, name: &str) -> Option<&(dyn ModuleT + 'static)> {
        self.modules
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, module)| module.as_ref())
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &dyn ModuleT)> {
        self.modules
            .iter()
            .map(|(name, module)| (name.as_str(), module.as_ref()))
    }
    pub fn remove(&mut self, name: &str) -> Option<Box<dyn ModuleT>> {
        let index = self.modules.iter().position(|(key, _)| key == name)?;
        Some(self.modules.remove(index).1)
    }
}

impl Index<&str> for ModuleDict {
    type Output = dyn ModuleT;

    fn index(&self, name: &str) -> &Self::Output {
        self.get(name).expect("unknown submodule")
    }
}
